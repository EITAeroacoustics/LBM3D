#include <SampleStorage.H>
#include "SurfaceData.H"
#include <ArchiveCollectives.H>
#include "CentroidFit.H"
#include "SurfelSampler.H"
#include "OutputMask.H"
#include <AMReX_BLProfiler.H>

#include <PhysicalPopulations.H>
#include <LBM3D.H>

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_BoxList.H>
#include <AMReX_CArena.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_FabArrayBase.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_Math.H>
#include <AMReX_MultiFab.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Utility.H>

#include <AMReX_BoxIterator.H>
#include <numeric>
#include <new>
#include <set>
#include <cstdio>
#include <stdexcept>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>
#include <unistd.h>

namespace lbm3d {

namespace surface {
struct WallTransfer::Scratch::Storage {
  SampleHostBuffer<double> values{SampleHostAllocator<double>()};
};
WallTransfer::Scratch::Scratch() = default;
WallTransfer::Scratch::~Scratch() = default;
WallTransfer::Scratch::Scratch(Scratch&&) noexcept = default;
WallTransfer::Scratch&
WallTransfer::Scratch::operator=(Scratch&&) noexcept = default;
double* WallTransfer::Scratch::data() noexcept {
  return storage ? storage->values.data() : nullptr;
}
std::size_t WallTransfer::Scratch::size() const noexcept {
  return storage ? storage->values.size() : 0;
}
void WallTransfer::Scratch::Grow(std::size_t count) try {
  if (count <= size())
    return;
  // The previous wall drained both sends and receives before returning.
  // Drop the old buffer before allocating its replacement.
  storage.reset();
  storage = std::make_unique<Storage>();
  storage->values.resize(count, amrex::GrowthStrategy::Exact);
} catch (std::bad_alloc const&) {
  amrex::Abort("Insufficient memory for wall exchange.");
  throw;
}
} // namespace surface

struct ShellBinding {
  OutputMask const* mask = nullptr;
  int level = -1;
  bool direct = false;
  std::vector<int> local_sources;
  std::vector<std::size_t> starts;
  amrex::Gpu::DeviceVector<amrex::Long> excluded;
  amrex::Gpu::DeviceVector<int> cells;
};

struct MomentGrid {
  amrex::BoxArray patches;
  amrex::DistributionMapping mapping;
  // Full selections keep the source BoxArray and its global indices.
  std::vector<int> selected_to_original;
  int Original(int patch) const noexcept {
    return selected_to_original.empty() ? patch : selected_to_original[patch];
  }
  // Valid cell offsets in local FAB order, including requests from peers.
  // Retain AMReX local order to count exclusions before field allocation.
  std::vector<int> local;
  std::vector<std::size_t> first;
  std::vector<int> cells;
  // Only live workspaces retain the device mask. Rotating through disjoint
  // grids with one workspace must not accumulate one buffer per wall.
  mutable std::weak_ptr<ShellBinding const> binding;
};

struct DeviceCentroids {
  amrex::Gpu::DeviceVector<std::size_t> starts;
  // Reuse both capacities when a frame alternates small and large patches.
  amrex::Gpu::DeviceVector<int> offsets;
  amrex::Gpu::DeviceVector<std::uint16_t> narrow;
  bool compact = false;
  amrex::Gpu::DeviceVector<double> weights;
  template <class F> void Bind(CentroidTable const& table, F visit) {
    visit(table.starts, starts);
    auto short_indices =
        std::get_if<std::vector<std::uint16_t>>(&table.offsets);
    compact = short_indices != nullptr;
    if (compact)
      visit(*short_indices, narrow);
    else
      visit(std::get<std::vector<int>>(table.offsets), offsets);
    visit(table.weights, weights);
  }
};

struct MomentFrame::Storage {
  amrex::MultiFab field;
  std::shared_ptr<MomentGrid const> grid;
  LBM3D const* owner = nullptr;
  int step = -1;
  std::shared_ptr<ShellBinding const> binding;
  DeviceCentroids staging;
  amrex::Gpu::DeviceVector<double> device;
  amrex::Gpu::PinnedVector<double> host;
  SampleHostBuffer<double> samples{SampleHostAllocator<double>()};
  bool multiple_batches = false;
  std::size_t peak_shell_cells = 0;
  bool checked_first_frame = false;

  std::span<double> Readback(std::size_t count) {
    AMREX_ALWAYS_ASSERT(count <=
                        (multiple_batches ? samples.size() : host.size()));
    return {multiple_batches ? samples.data() : host.data(), count};
  }

  bool Matches(SurfaceSamplingPlan const& plan, OutputMask const& mask,
               int level, bool direct = false) const {
    return grid == plan.grid && binding && binding->mask == &mask &&
           binding->level == level && binding->direct == direct;
  }
};
MomentFrame::MomentFrame() : storage(std::make_unique<Storage>()) {}
MomentFrame::~MomentFrame() = default;
void MomentFrame::Begin() { storage->owner = nullptr; }

void MomentFrame::AddStorage(SampleStorage& bytes,
                             SurfaceSamplingPlan const& plan) const {
  auto const& work = *storage;
  auto const& t = work.staging;
  bytes.device += CapacityBytes(t.starts, t.offsets, t.narrow, t.weights);
  if (work.binding) {
    bytes.device += CapacityBytes(work.binding->excluded, work.binding->cells);
    bytes.host +=
        CapacityBytes(work.binding->starts, work.binding->local_sources);
  }
  bytes.device += CapacityBytes(work.device);
  bytes.device += LocalFabBytes(work.field);
  bytes.pinned += CapacityBytes(work.host);
  bytes.host += CapacityBytes(work.samples);
  plan.AddTables(bytes, true);
}

void SurfaceSamplingPlan::AddTables(SampleStorage& bytes,
                                    bool include_grid) const {
  bytes.host += CapacityBytes(tables, facets, local_patches);
  if (include_grid && grid)
    bytes.host += CapacityBytes(grid->selected_to_original, grid->local,
                                grid->first, grid->cells);
  for (auto const& t : tables) {
    bytes.host += CapacityBytes(t.starts, t.weights, t.diagnostics);
    bytes.host +=
        std::visit([](auto const& v) { return CapacityBytes(v); }, t.offsets);
    if (t.resident)
      bytes.device += CapacityBytes(t.resident->starts, t.resident->offsets,
                                    t.resident->narrow, t.resident->weights);
  }
  for (auto const& b : facets) {
    bytes.host += CapacityBytes(b.facets);
    for (auto const& face : b.facets)
      bytes.host += CapacityBytes(face.vertices);
  }
}

namespace {

constexpr int density_ghost_cells = surface_ghost_cells;
constexpr std::size_t moment_bytes = 4 * sizeof(amrex::Real);
constexpr std::size_t address_limit = SampleStorage::limit;

// SelectBoxes checks both factors against INT_MAX before the grid is bound.
// Count owners, not local facets: a rank may supply only remote requests.
std::size_t LocalShellCells(amrex::BoxArray const& boxes,
                            amrex::DistributionMapping const& mapping) {
  static_assert(sizeof(std::size_t) >= 8);
  std::size_t cells = 0;
  int const rank = amrex::ParallelDescriptor::MyProc();
  for (int i = 0; i < boxes.size(); ++i)
    if (mapping[i] == rank)
      cells += SurfacePatchCells(boxes[i]);
  return cells;
}

void CheckShell(std::size_t cells, std::size_t width, std::size_t limit,
                char const* stage) {
  std::string error;
  if (cells > limit / width)
    error = std::string(stage) +
            " shell exceeds capacity: cells=" + std::to_string(cells) +
            " bytes_per_cell=" + std::to_string(width) +
            " limit_bytes=" + std::to_string(limit);
  support::CheckRanks(error);
}

// Pinning cannot exceed physical RAM. Current system free memory is not
// a hard limit, and page-lock quotas differ across accelerator backends.
std::size_t MarkLimit() {
#if defined(AMREX_USE_CUDA) && defined(_SC_PHYS_PAGES)
  auto const pages = sysconf(_SC_PHYS_PAGES);
  auto const size = sysconf(_SC_PAGESIZE);
  if (pages > 0 && size > 0 && std::size_t(pages) <= address_limit / size)
    return std::size_t(pages) * size;
#endif
  return address_limit;
}

std::size_t MomentLimit([[maybe_unused]] bool first_frame) {
#ifdef AMREX_USE_CUDA
  auto const* arena = amrex::The_Arena();
  if (!arena->isHostAccessible()) {
    std::size_t const total = amrex::Gpu::Device::totalGlobalMem();
    // Initial temporaries may be released before sampling. Recheck after
    // solver and CSR allocation, crediting reusable arena space only once.
    auto const* pool = dynamic_cast<amrex::CArena const*>(arena);
    if (!first_frame || !pool)
      return total;
    std::size_t const reserved = pool->heap_space_used();
    std::size_t const used = pool->heap_space_actually_used();
    auto const reusable = reserved - std::min(used, reserved);
    auto const free = std::min(total, amrex::Gpu::Device::freeMemAvailable());
    return free + std::min(total - free, reusable);
  }
#endif
  return address_limit;
}

void CheckSamplingBudget(SampleStorage const& bytes, std::size_t pin_limit,
                         std::size_t device_limit, bool report,
                         char const* phase = nullptr) {
  namespace pd = amrex::ParallelDescriptor;
  auto const host = bytes.HostBytes();
  auto const owner = case_io::FirstFailure(
      host > address_limit || bytes.pinned > pin_limit ||
      bytes.device > address_limit || bytes.device > device_limit);
  if (owner != pd::NProcs()) {
    auto const reason = "host_bytes=" + std::to_string(host) +
                        " pinned_bytes=" + std::to_string(bytes.pinned) +
                        " pinned_limit=" + std::to_string(pin_limit) +
                        " device_bytes=" + std::to_string(bytes.device) +
                        " device_limit=" + std::to_string(device_limit);
    throw std::runtime_error(
        (phase ? std::string("combined capacity exceeded phase=") + phase +
                     " rank="
               : std::string("sampling capacity exceeded rank=")) +
        std::to_string(owner) + " " + case_io::FailureMessage(owner, reason));
  }
  if (report) {
    amrex::Long local[]{amrex::Long(host), amrex::Long(bytes.pinned),
                        amrex::Long(bytes.device)};
    amrex::Long peak[3];
    std::copy_n(local, 3, peak);
    pd::ReduceLongMax(peak, 3);
    int rank[3];
    for (int i = 0; i < 3; ++i)
      rank[i] = local[i] == peak[i] ? pd::MyProc() : pd::NProcs();
    pd::ReduceIntMin(rank, 3);
    // Rank counts are int. Summing the high and low 32-bit halves cannot
    // overflow Long even for synthetic layouts near the address limit.
    amrex::Long parts[6];
    for (int i = 0; i < 3; ++i) {
      parts[2 * i] = local[i] >> 32;
      parts[2 * i + 1] = local[i] & 0xffffffffLL;
    }
    pd::ReduceLongSum(parts, 6);
    auto total = [&](int i) -> amrex::Long {
      auto hi = parts[2 * i] + (parts[2 * i + 1] >> 32);
      return hi > (std::numeric_limits<amrex::Long>::max() >> 32)
                 ? -1
                 : (hi << 32) + (parts[2 * i + 1] & 0xffffffffLL);
    };
    amrex::Print() << (phase ? std::string("COMBINED_CAPACITY phase=") + phase
                             : std::string("SAMPLING_CAPACITY"))
                   << " host_bytes=" << peak[0] << " host_rank=" << rank[0]
                   << " pinned_subset_bytes=" << peak[1]
                   << " pinned_rank=" << rank[1] << " device_bytes=" << peak[2]
                   << " device_rank=" << rank[2]
                   << " job_host_bytes=" << total(0)
                   << " job_pinned_subset_bytes=" << total(1)
                   << " job_device_bytes=" << total(2)
                   << (phase ? " scope=known_arrays"
                             : " excludes=solver_AA,halo,optional_cache,"
                               "fab_padding,pool_reservation,runtime_overhead")
                   << '\n';
    if (phase)
      return;
    // No promise that a snapshot stays valid until first use. Only advise
    // here; the first-frame shell guard still checks at allocation time.
    int const limited = case_io::FirstFailure(bytes.device > MomentLimit(true));
    if (limited != pd::NProcs())
      amrex::Print()
          << "WARNING sampling arrays exceed current device headroom rank="
          << limited << "\n";
  }
}

// Count and materialize from the same ordered intersection. A direct
// moment source fills the whole valid box, whereas AA fills only requested
// supports (including remote ghost requests).
template <class Visit>
void VisitExcluded(MomentGrid const& grid, std::size_t i,
                   OutputMask const& mask, int level, bool direct,
                   Visit visit) {
  auto next = grid.first[i];
  auto const end = grid.first[i + 1];
  for (auto const& entry : mask.Entries(level, grid.Original(grid.local[i]))) {
    if (!direct) {
      while (next < end && grid.cells[next] < entry.offset)
        ++next;
      if (next == end)
        break;
      if (grid.cells[next] != entry.offset)
        continue;
    }
    visit(entry.offset);
  }
}

std::shared_ptr<ShellBinding const> ExistingBinding(MomentGrid const& grid,
                                                    OutputMask const& mask,
                                                    int level, bool direct) {
  if (auto cached = grid.binding.lock(); cached && cached->mask == &mask &&
                                         cached->level == level &&
                                         cached->direct == direct)
    return cached;
  return {};
}

// Convert valid-box indices to offsets in the grown density component once.
// The device list lives through all MFIter streams and the halo exchange.
std::shared_ptr<ShellBinding const> BindShell(amrex::FabArrayBase const& source,
                                              amrex::FabArrayBase const& field,
                                              MomentGrid const& grid,
                                              OutputMask const& mask, int level,
                                              bool direct) {
  if (auto cached = ExistingBinding(grid, mask, level, direct))
    return cached;
  auto binding = std::make_shared<ShellBinding>();
  auto& work = *binding;
  work.mask = &mask;
  work.level = level;
  work.direct = direct;
  auto const& patches = field.IndexArray();
  AMREX_ALWAYS_ASSERT(patches.size() == grid.local.size());
  work.starts.reserve(patches.size() + 1);
  work.starts.push_back(0);
  // Full selections preserve AMReX global IDs and local FAB order.
  bool const identity =
      grid.selected_to_original.empty() && source.IndexArray() == patches;
  if (!identity)
    work.local_sources.reserve(patches.size());
  for (std::size_t i = 0; i < patches.size(); ++i) {
    int const patch = patches[i];
    auto const id = grid.Original(patch);
    if (!identity) {
      int const local = source.localindex(id);
      AMREX_ALWAYS_ASSERT(local >= 0);
      work.local_sources.push_back(local);
    }
    AMREX_ALWAYS_ASSERT(patch == grid.local[i]);
    auto n = work.starts.back();
    VisitExcluded(grid, i, mask, level, direct, [&](auto) { ++n; });
    work.starts.push_back(n);
  }
  if (work.starts.back()) {
    SampleHostBuffer<amrex::Long> offsets{SampleHostAllocator<amrex::Long>()};
    offsets.resize(work.starts.back(), amrex::GrowthStrategy::Exact);
    for (std::size_t i = 0; i < patches.size(); ++i) {
      auto const& valid = grid.patches[patches[i]];
      auto const grown = amrex::grow(valid, density_ghost_cells);
      auto slot = work.starts[i];
      VisitExcluded(grid, i, mask, level, direct, [&](auto cell) {
        offsets[slot++] = grown.index(valid.atOffset(cell));
      });
      AMREX_ALWAYS_ASSERT(slot == work.starts[i + 1]);
    }
    work.excluded.resize(offsets.size(), amrex::GrowthStrategy::Exact);
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, offsets.begin(), offsets.end(),
                     work.excluded.begin());
  }
  if (!direct && !grid.cells.empty()) {
    work.cells.resize(grid.cells.size(), amrex::GrowthStrategy::Exact);
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, grid.cells.begin(),
                     grid.cells.end(), work.cells.begin());
  }
  grid.binding = binding;
  return binding;
}

template <int N, class Source>
void FillMomentShell(Source const& solver, OutputMask const& mask,
                     int finest_level, SurfaceSamplingPlan const& plan,
                     MomentCost& cost, MomentFrame::Storage& frame) {
  // Check once per workspace on all ranks, independent of local work or
  // rebinds. Joint observers own one frame each, checked in allocation order.
  if constexpr (N == 4) {
    if (!frame.checked_first_frame) {
      CheckShell(std::max(frame.peak_shell_cells, plan.local_shell_cells),
                 moment_bytes, MomentLimit(true), "FW-H first frame");
      frame.checked_first_frame = true;
    }
  }
  double start = amrex::second();
  constexpr bool direct = std::is_same_v<Source, amrex::MultiFab>;
  auto const& distribution = [&]() -> auto const& {
    if constexpr (direct)
      return solver;
    else
      return solver.DistributionState();
  }();
  auto& rho = frame.field;
  bool const rebind = !frame.Matches(plan, mask, finest_level, direct);
  if (rebind || rho.nComp() != N) {
    rho.clear();
    // Drop old indices before allocating a different grid's shell.
    if (rebind)
      frame.binding.reset();
    rho.define(plan.grid->patches, plan.grid->mapping, N, density_ghost_cells);
    if (rebind) {
      frame.binding =
          BindShell(distribution, rho, *plan.grid, mask, finest_level, direct);
      frame.grid = plan.grid;
    }
    // A change of source kind also resets all slots. In sparse mode
    // unrequested valid cells and uncovered ghosts stay invalid.
    rho.setVal(std::numeric_limits<double>::quiet_NaN());
  }
  auto const& work = *frame.binding;
  auto const physical = [&]() {
    if constexpr (direct)
      return nullptr;
    else
      return solver.MakePhysicalPopulationReader();
  }();
  for (amrex::MFIter mfi(rho, false); mfi.isValid(); ++mfi) {
    auto const local = mfi.LocalIndex();
    int const original_local_box =
        work.local_sources.empty() ? local : work.local_sources[local];
    auto const& source = distribution.atLocalIdx(original_local_box);
    auto& shell = rho[mfi];
    auto const output = shell.array();
    if constexpr (direct) {
      // Region owners already provide all moments, including neighboring
      // valid cells required by the region view.
      auto const& valid = mfi.validbox();
      shell.copy<amrex::RunOn::Device>(source, valid, 0, valid, 0, N);
    } else {
      auto const first = plan.grid->first[local];
      int const size = int(plan.grid->first[local + 1] - first);
      if (!size)
        continue;
      auto const* cells = work.cells.data() + first;
      auto const field = source.const_array();
      auto const indexer = amrex::BoxIndexer(mfi.validbox());
      amrex::ParallelFor(size, [=] AMREX_GPU_DEVICE(int index) noexcept {
        auto const cell = indexer(cells[index]);
        int const i = cell.x, j = cell.y, k = cell.z;
        auto const m = physical.ReadMoments(field, original_local_box, i, j, k);
        output(i, j, k) = m.rho;
        if constexpr (N == 4) {
          output(i, j, k, 1) = m.ux;
          output(i, j, k, 2) = m.uy;
          output(i, j, k, 3) = m.uz;
        }
      });
    }
    auto const start = work.starts[local];
    auto const count = work.starts[local + 1] - start;
    if (count) {
      auto const* offsets = work.excluded.data() + start;
      auto* values = shell.dataPtr();
      double const invalid = std::numeric_limits<double>::quiet_NaN();
      amrex::ParallelFor(count,
                         [=] AMREX_GPU_DEVICE(std::size_t index) noexcept {
                           values[offsets[index]] = invalid;
                         });
    }
  }
  double halo = amrex::second();
  rho.FillBoundary();
  cost.shell += halo - start;
  cost.halo += amrex::second() - halo;
}

} // namespace

void SurfaceSamplingPlan::FrameSize::Include(SurfaceSamplingPlan const& plan,
                                             bool direct,
                                             OutputMask const* mask,
                                             int level) {
  auto field = SampleStorage::Bytes(plan.local_shell_cells, moment_bytes);
  // Count only newly allocated bindings. The native density observer may
  // already own this exact grid, level, mask and AA index list.
  if (plan.grid &&
      !(mask && ExistingBinding(*plan.grid, *mask, level, direct))) {
    auto const& grid = *plan.grid;
    if (!direct)
      field = SampleStorage::Sum(
          field, SampleStorage::VectorBytes(grid.cells.size(), sizeof(int)));
    if (mask) {
      std::size_t count = 0;
      for (std::size_t i = 0; i < grid.local.size(); ++i)
        VisitExcluded(grid, i, *mask, level, direct, [&](auto) { ++count; });
      field = SampleStorage::Sum(
          field, SampleStorage::VectorBytes(count, sizeof(amrex::Long)));
      binding_scratch = std::max(
          binding_scratch, SampleStorage::Bytes(count, sizeof(amrex::Long)));
      auto host = SampleStorage::Bytes(grid.first.size(), sizeof(std::size_t));
      if (!grid.selected_to_original.empty())
        host = SampleStorage::Sum(
            host, SampleStorage::Bytes(grid.local.size(), sizeof(int)));
      binding_host = std::max(binding_host, host);
    }
  }
  field_bytes = std::max(field_bytes, field);
  auto const n = plan.BatchElements(4);
  batch = std::max(batch, n);
  auto const total = 4 * plan.local_facets;
  if (total > n)
    samples = std::max(samples, total);
  else
    pinned = std::max(pinned, n);
  // Cache uploads replace staging with at least as many device bytes.
  // Different walls can independently grow both widths of index buffer.
  staging.starts = std::max(staging.starts, plan.staging.starts);
  staging.offsets = std::max(staging.offsets, plan.staging.offsets);
  staging.narrow = std::max(staging.narrow, plan.staging.narrow);
}

SampleStorage SurfaceSamplingPlan::FrameSize::Total() const {
  SampleStorage bytes{
      SampleStorage::Sum(binding_host,
                         SampleStorage::Bytes(samples, sizeof(double))),
      SampleStorage::VectorBytes(pinned, sizeof(double)), field_bytes};
  auto add = [&](std::size_t n, std::size_t width) {
    bytes.Add({0, 0, SampleStorage::VectorBytes(n, width)});
  };
  add(batch, sizeof(double));
  add(staging.starts, sizeof(std::size_t));
  add(staging.offsets, sizeof(int));
  add(staging.narrow, sizeof(std::uint16_t));
  add(std::max(staging.offsets, staging.narrow), sizeof(double));
  return bytes;
}

void SampleStorage::CheckCapacity(bool report, char const* phase) const {
  CheckSamplingBudget(*this, MarkLimit(), MomentLimit(false), report, phase);
}

void MomentFrame::CheckAvailable(SampleStorage const& pending) {
  CheckSamplingBudget(pending, MarkLimit(), MomentLimit(true), false);
}

bool MomentFrame::HasSource(bool direct) const {
  return storage->binding && storage->binding->direct == direct;
}

bool MomentFrame::ReleaseShell() {
  auto& frame = *storage;
  if (!frame.grid)
    return false;
  frame.owner = nullptr;
  frame.field.clear();
  frame.binding.reset();
  // Retain the fixed grid identity on rejection. A retry must not count
  // the unchanged staging and readback arrays twice.
  return true;
}

void MomentFrame::PlanStorage(std::size_t peak_cells, bool sample,
                              bool report) {
  storage->peak_shell_cells = peak_cells;
  if (sample)
    CheckShell(peak_cells, moment_bytes, MomentLimit(false), "FW-H plan");
  if (!report)
    return;
  namespace pd = amrex::ParallelDescriptor;
  amrex::Long peak = peak_cells;
  pd::ReduceLongMax(peak);
  int rank = peak_cells == std::size_t(peak) ? pd::MyProc() : pd::NProcs();
  pd::ReduceIntMin(rank);
  // All selected grids use subsets of the same source partition. The sum
  // of rank maxima is bounded by the complete grid (INT_MAX squared).
  amrex::Long sum = peak_cells;
  pd::ReduceLongSum(sum);
  amrex::Print() << "FWH_SHELL peak_rank=" << rank
                 << " sum_rank_peak_cells=" << sum
                 << " bind_pinned_max_bytes=" << peak * sizeof(int)
                 << " first_frame_device_max_bytes="
                 << (sample ? peak * moment_bytes : 0)
                 << " excludes=stencils,halo,staging,arena_padding\n";
}

void SurfaceSamplingPlan::StagingSize::Include(SurfaceStencil const& table) {
  if (table.weights.empty())
    return;
  starts = std::max(starts, table.starts.size());
  auto& count = std::holds_alternative<std::vector<int>>(table.offsets)
                    ? offsets
                    : narrow;
  // A CSR entry always pairs one index with one weight.
  count = std::max(count, table.weights.size());
}

// Keep diagnostics in logical CSR bytes. Capacity is charged per vector
// including any Arena rounding, even with exact growth requested.
static std::size_t CacheBlocks(SurfaceSamplingPlan& plan, std::size_t& budget) {
  std::size_t used = 0;
  SurfaceSamplingPlan::StagingSize staging;
  for (auto& t : plan.tables) {
    if (t.resident || t.weights.empty())
      continue;
    auto const [count, width] = std::visit(
        [](auto const& offsets) {
          return std::pair{offsets.size(), sizeof(offsets[0])};
        },
        t.offsets);
    auto const entries = t.weights.size();
    auto const needed = SampleStorage::Sum(
        SampleStorage::VectorBytes(t.starts.size(), sizeof(std::size_t)),
        SampleStorage::Sum(
            SampleStorage::VectorBytes(count, width),
            SampleStorage::VectorBytes(entries, sizeof(double))));
    if (needed > budget || needed > address_limit) {
      staging.Include(t);
      continue;
    }
    budget -= needed;
    used += t.starts.size() * sizeof(std::size_t) + count * width +
            entries * sizeof(double);
    auto table = std::make_shared<DeviceCentroids>();
    // Static device capacities must fit the declared CSR budget.
    table->Bind(t, [](auto const& src, auto& dst) {
      dst.resize(src.size(), amrex::GrowthStrategy::Exact);
      amrex::Gpu::copy(amrex::Gpu::hostToDevice, src.begin(), src.end(),
                       dst.begin());
    });
    t.resident = std::move(table);
    // Upload is synchronous. Release the host CSR only for resident tables.
    decltype(t.starts){}.swap(t.starts);
    t.offsets.emplace<std::vector<int>>();
    decltype(t.weights){}.swap(t.weights);
  }
  plan.staging = staging;
  return used;
}

std::size_t CentroidBudget::Cache(SurfaceSamplingPlan& plan) {
  if (!remaining)
    remaining = std::min<std::size_t>(
        32u << 20, amrex::Gpu::Device::freeMemAvailable() / 64);
  auto const available = MomentLimit(true);
  auto const spare = available - std::min(available, frame_bytes);
  auto const limit = std::min(*remaining, spare);
  auto left = limit;
  auto const bytes = CacheBlocks(plan, left);
  *remaining -= limit - left;
  return bytes;
}

std::size_t CacheCentroids(SurfaceSamplingPlan& plan, std::size_t budget) {
  return CacheBlocks(plan, budget);
}

namespace {
template <int N, class Offset>
void Reconstruct(int n, double* out, double const* field, amrex::Long stride,
                 Offset const* o, double const* w, std::size_t const* s) {
  amrex::ParallelFor(n, [=] AMREX_GPU_DEVICE(int i) noexcept {
    int bad =
        ApplyCentroid<N>(out + N * i, field, stride, o, w, s[i], s[i + 1]);
    if (bad >= 0) {
      out[N * i] = -double(bad + 1);
    } else if (!(out[N * i] > 0)) {
      out[N * i] = 0;
    }
  });
}

template <int N>
void SubmitCentroids(amrex::FArrayBox const& fab, int n,
                     CentroidTable const& table, DeviceCentroids& staging,
                     double* out) {
  // The plan owns immutable host tables through readback. This stream
  // finishes using the staging arrays before the next upload reuses them.
  if (!table.resident)
    staging.Bind(table, [](auto const& src, auto& dst) {
      amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, src.begin(), src.end(),
                            dst.begin());
    });
  auto const& device_table = table.resident ? *table.resident : staging;
  auto const* s = device_table.starts.data();
  auto const* w = device_table.weights.data();
  auto const* field = fab.dataPtr();
  auto stride = fab.box().numPts();
  if (device_table.compact)
    Reconstruct<N>(n, out, field, stride, device_table.narrow.data(), w, s);
  else
    Reconstruct<N>(n, out, field, stride, device_table.offsets.data(), w, s);
}

template <int N>
std::string CheckCentroids(amrex::MultiFab const& field,
                           SurfaceSamplingPlan const& plan,
                           std::span<double const> values) {
  for (std::size_t i = 0; i < plan.tables.size(); ++i) {
    auto const& table = plan.tables[i];
    auto location = [&](std::size_t row) {
      if (!plan.facets.empty()) {
        auto const& box = plan.facets[i];
        return support::Location(plan.label, box, box.facets[row]);
      }
      auto const& id = table.diagnostics[row];
      auto const& fab = field.atLocalIdx(plan.local_patches[i]);
      auto const iv = fab.box().atOffset(id.offset);
      return support::Location(plan.label, table.box_id, id.subcell,
                               {iv[0], iv[1], iv[2]});
    };
    for (std::size_t row = 0; row < table.rows; ++row) {
      if (values[0] < 0) {
        auto const& fab = field.atLocalIdx(plan.local_patches[i]);
        auto iv = fab.box().atOffset(int(-values[0]) - 1);
        return location(row) + " invalid fluid support (" +
               std::to_string(iv[0]) + "," + std::to_string(iv[1]) + "," +
               std::to_string(iv[2]) + ")";
      }
      for (int c = 0; c < N; ++c)
        if (!std::isfinite(values[c]) || (!c && values[0] <= 0))
          return location(row) + " invalid reconstructed field";
      values = values.subspan(N);
    }
  }
  return {};
}
} // namespace

// Mark each referenced slot directly in its original three-ghost box.
// SumBoundary reduces remote and local ghost demands to the owning valid
// cell. The transient mark field never outlives this static binding.
static void BindSupportCells(MomentGrid& grid, amrex::iMultiFab& marks,
                             std::span<SurfaceSamplingPlan* const> plans) {
  for (int id : marks.IndexArray()) {
    auto& fab = marks[id];
    std::fill_n(fab.dataPtr(), fab.box().numPts(), 0);
  }
  for (auto const* plan : plans)
    for (std::size_t i = 0; i < plan->tables.size(); ++i) {
      auto const& table = plan->tables[i];
      if (!table.rows)
        continue;
      AMREX_ALWAYS_ASSERT(!table.resident);
      auto* flags = marks.atLocalIdx(plan->local_patches[i]).dataPtr();
      std::visit(
          [&](auto const& offsets) {
            for (auto offset : offsets)
              flags[offset] = 1;
          },
          table.offsets);
    }
  marks.SumBoundary();
  amrex::Gpu::streamSynchronize();
  auto const& patches = marks.IndexArray();
  grid.local.assign(patches.begin(), patches.end());
  grid.first.reserve(marks.local_size() + 1);
  grid.first.push_back(0);
  for (int id : marks.IndexArray()) {
    auto const& valid = grid.patches[id];
    auto const& fab = marks[id];
    for (amrex::BoxIterator it(valid); it.ok(); ++it)
      if (fab(it()))
        grid.cells.push_back(int(valid.index(it())));
    grid.first.push_back(grid.cells.size());
  }
}

static void BindGrid(std::span<SurfaceSamplingPlan* const> plans,
                     std::vector<int> needed, amrex::BoxArray const& boxes,
                     amrex::DistributionMapping const& mapping) {
  auto grid = std::make_shared<MomentGrid>();
  if (std::find(needed.begin(), needed.end(), 0) == needed.end()) {
    grid->patches = boxes;
    grid->mapping = mapping;
  } else {
    amrex::BoxList selected;
    amrex::Vector<int> owners;
    for (int i = 0; i < boxes.size(); ++i)
      if (needed[i]) {
        grid->selected_to_original.push_back(i);
        selected.push_back(boxes[i]);
        owners.push_back(mapping[i]);
      }
    grid->patches = amrex::BoxArray(std::move(selected));
    grid->mapping = amrex::DistributionMapping(std::move(owners));
  }

  auto const cells = LocalShellCells(grid->patches, grid->mapping);
  CheckShell(cells, sizeof(int), MarkLimit(), "surface binding");
  // SumBoundary also uses AMReX internal temporaries in the default
  // arena. Keep GPU execution enabled even with host-staged MPI.
  amrex::Gpu::LaunchSafeGuard launch(true);
  auto* arena = amrex::The_Pinned_Arena();
  amrex::iMultiFab marks(grid->patches, grid->mapping, 1, density_ghost_cells,
                         amrex::MFInfo().SetArena(arena));

  // Reuse the mark field's local FAB order and the consumed selection.
  std::fill(needed.begin(), needed.end(), -1);
  int local = 0;
  for (int patch : marks.IndexArray())
    needed[grid->Original(patch)] = local++;
  for (auto* plan : plans) {
    plan->grid = grid;
    plan->local_shell_cells = cells;
    plan->local_patches.resize(plan->tables.size());
    for (std::size_t i = 0; i < plan->tables.size(); ++i) {
      auto const& table = plan->tables[i];
      int const slot = table.rows ? needed[table.box_id] : -1;
      AMREX_ALWAYS_ASSERT(!table.rows || slot >= 0);
      plan->local_patches[i] = slot;
    }
  }
  BindSupportCells(*grid, marks, plans);
}

void ShareMomentGrid(std::vector<SurfaceSamplingPlan*> const& plans,
                     amrex::BoxArray const& boxes,
                     amrex::DistributionMapping const& mapping,
                     std::vector<int> needed) {
  if (needed.empty()) {
    if (plans.size() < 2)
      return;
    needed.resize(boxes.size());
    for (auto plan : plans)
      for (int patch = 0; patch < plan->grid->patches.size(); ++patch)
        needed[plan->grid->Original(patch)] = 1;
  }
  AMREX_ALWAYS_ASSERT(needed.size() == boxes.size());
  BindGrid(plans, std::move(needed), boxes, mapping);
}

SurfaceSamplingPlan MakeSurfaceSamplingPlan(
    amrex::Geometry const& geom, amrex::BoxArray const& boxes,
    amrex::DistributionMapping const& mapping, OutputMask const& mask,
    int level, std::vector<SurfelBoxData> facets, std::string label,
    std::vector<SurfelBoxData> const* all_bodies, SupportSearch search,
    std::optional<std::vector<SurfaceStencil>> prepared,
    std::vector<int>* deferred_selection,
    std::vector<FacetProjection> const* projections) {
  SurfaceSamplingPlan plan;
  plan.label = std::move(label) + " level=" + std::to_string(level);
  plan.facets = std::move(facets);
  auto layout = support::NeededBoxes(boxes, plan.facets, !prepared);
  if (!prepared) {
    std::string error;
    layout.projections = projections;
    prepared = support::Build(geom, boxes, mapping, mask, level, plan.facets,
                              plan.label, all_bodies, search, layout, error);
    support::CheckRanks(error);
  }
  AMREX_ALWAYS_ASSERT(prepared->size() == plan.facets.size());
  plan.tables.reserve(prepared->size());
  for (auto& table : *prepared) {
    auto const count = table.starts.size() - 1;
    plan.local_facets += count;
    plan.largest_block = std::max(plan.largest_block, count);
    plan.staging.Include(table);
    auto const& box = plan.facets[plan.tables.size()];
    AMREX_ALWAYS_ASSERT(count == box.facets.size());
    plan.tables.push_back({std::move(table), {}, box.box_id, count, {}});
  }
  if (deferred_selection) {
    auto& selected = *deferred_selection;
    if (selected.empty())
      selected = std::move(layout.needed);
    else {
      AMREX_ALWAYS_ASSERT(selected.size() == layout.needed.size());
      for (std::size_t i = 0; i < selected.size(); ++i)
        selected[i] |= layout.needed[i];
    }
  } else
    BindGrid(std::array{&plan}, std::move(layout.needed), boxes, mapping);
  return plan;
}

template <int N>
static std::span<double const>
SampleFields(int step, MomentFrame::Storage& work,
             SurfaceSamplingPlan const& plan, MomentCost& cost) {
  double start = amrex::second();
  auto const total = N * plan.local_facets;
  auto const capacity = plan.BatchElements(N);
  auto grow = [](auto& dst, std::size_t size) {
    if (dst.size() < size) {
      // The previous wall has drained its transfers. Release an undersized
      // allocation before acquiring the next, not just its logical length.
      dst.clear();
      if (size > dst.capacity())
        dst.shrink_to_fit();
      dst.resize(size, amrex::GrowthStrategy::Exact);
    }
  };
  auto const& sizes = plan.staging;
  grow(work.staging.starts, sizes.starts);
  grow(work.staging.offsets, sizes.offsets);
  grow(work.staging.narrow, sizes.narrow);
  grow(work.staging.weights, std::max(sizes.offsets, sizes.narrow));
  grow(work.device, capacity);
  // Borrow a single pinned batch or read each batch directly into its
  // final range in ordinary host memory. Never resize in flight.
  work.multiple_batches = total > capacity;
  if (work.multiple_batches)
    grow(work.samples, total);
  else
    grow(work.host, capacity);
  auto samples = work.Readback(total);

  std::size_t offset = 0, used = 0;
  auto flush = [&]() {
    if (!used)
      return;
    amrex::Gpu::copyAsync(amrex::Gpu::deviceToHost, work.device.begin(),
                          work.device.begin() + used, samples.data() + offset);
    amrex::Gpu::streamSynchronize();
    offset += used;
    used = 0;
  };
  for (std::size_t i = 0; i < plan.tables.size(); ++i) {
    auto const& table = plan.tables[i];
    auto const count = N * table.rows;
    if (!count)
      continue;
    if (count > capacity - used)
      flush();
    auto const& fab = work.field.atLocalIdx(plan.local_patches[i]);
    SubmitCentroids<N>(fab, int(table.rows), table, work.staging,
                       work.device.data() + used);
    used += count;
  }
  flush();
  AMREX_ALWAYS_ASSERT(offset == total);
  auto error = CheckCentroids<N>(work.field, plan, samples);
  if (!error.empty())
    error += " step=" + std::to_string(step);
  support::CheckRanks(error);
  cost.reconstruction += amrex::second() - start;
  return samples;
}
std::span<double const> SampleSurfaceDensity(LBM3D const& finest,
                                             OutputMask const& mask, int level,
                                             SurfaceSamplingPlan const& plan,
                                             MomentFrame& frame) {
  MomentCost cost;
  BL_PROFILE("LBM.SampleSurfaceDensity");
  frame.Begin();
  // Only reuse a checked wall frame after native sampling has initialized
  // its own output buffer. All ranks decide before inspecting local counts.
  if (auto wall = plan.wall_frame.lock();
      wall && frame.storage->Matches(plan, mask, level) &&
      wall->storage->binding == frame.storage->binding &&
      wall->storage->owner == &finest && wall->storage->step == finest.Step()) {
    // Pack permutes the archive rows, never this local [rho,u,v,w] readback.
    auto const fields = wall->storage->Readback(4 * plan.local_facets);
    auto density = frame.storage->Readback(plan.local_facets);
    for (std::size_t i = 0; i < density.size(); ++i)
      density[i] = fields[4 * i];
    return density;
  }
  FillMomentShell<1>(finest, mask, level, plan, cost, *frame.storage);
  return SampleFields<1>(finest.Step(), *frame.storage, plan, cost);
}
std::span<double const> SampleRegionMoments(
    amrex::MultiFab const& moments, int step, OutputMask const& mask, int level,
    SurfaceSamplingPlan const& plan, MomentCost& cost, MomentFrame& frame) {
  frame.Begin();
  FillMomentShell<4>(moments, mask, level, plan, cost, *frame.storage);
  return SampleFields<4>(step, *frame.storage, plan, cost);
}
std::span<double const> SampleSurfaceMoments(LBM3D const& finest,
                                             OutputMask const& mask, int level,
                                             SurfaceSamplingPlan const& plan,
                                             MomentCost& cost,
                                             MomentFrame& frame) {
  BL_PROFILE("LBM.SampleSurfaceMoments");
  auto& work = *frame.storage;
  // Equal global selections take the same branch on every rank, including
  // ranks with no local facets. Only the current frame may skip a fill.
  if (work.owner != &finest || work.step != finest.Step() ||
      !work.Matches(plan, mask, level)) {
    FillMomentShell<4>(finest, mask, level, plan, cost, work);
  }
  auto fields = SampleFields<4>(finest.Step(), work, plan, cost);
  work.owner = &finest;
  work.step = finest.Step();
  return fields;
}
} // namespace lbm3d
