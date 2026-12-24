#include <SampleStorage.H>
#include "CentroidFit.H"
#include "SurfelSampler.H"
#include "OutputMask.H"
#include <AMReX_BLProfiler.H>

#include <PhysicalPopulations.H>
#include <LBM3D.H>

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_BoxList.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_FabArrayBase.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_Math.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Utility.H>

#include <AMReX_BoxIterator.H>
#include <numeric>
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

namespace lbm3d {

struct MomentGrid {
  amrex::BoxArray patches;
  amrex::DistributionMapping mapping;
  std::vector<int> selected_to_original;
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
  OutputMask const* mask = nullptr;
  int level = -1;
  std::vector<int> local_sources;
  std::vector<std::size_t> starts;
  amrex::Gpu::DeviceVector<amrex::Long> excluded;
  DeviceCentroids staging;
  amrex::Gpu::DeviceVector<double> device;
  amrex::Gpu::PinnedVector<double> host;
  std::vector<double> samples;
};
MomentFrame::MomentFrame() : storage(std::make_unique<Storage>()) {}
MomentFrame::~MomentFrame() = default;
void MomentFrame::Begin() { storage->owner = nullptr; }

void MomentFrame::AddStorage(SampleStorage& bytes,
                             SurfaceSamplingPlan const& plan) const {
  auto const& work = *storage;
  auto add = [&](DeviceCentroids const& t) {
    bytes.device += CapacityBytes(t.starts, t.offsets, t.narrow, t.weights);
  };
  add(work.staging);
  bytes.device += CapacityBytes(work.device, work.excluded);
  bytes.device += LocalFabBytes(work.field);
  bytes.pinned += CapacityBytes(work.host);
  bytes.host += CapacityBytes(work.starts, work.samples, work.local_sources,
                              plan.tables, plan.facets, plan.local_patches);
  if (plan.grid)
    bytes.host += CapacityBytes(plan.grid->selected_to_original);
  for (auto const& t : plan.tables) {
    bytes.host += CapacityBytes(t.starts, t.weights);
    bytes.host +=
        std::visit([](auto const& v) { return CapacityBytes(v); }, t.offsets);
    if (t.resident)
      add(*t.resident);
  }
  for (auto const& b : plan.facets) {
    bytes.host += CapacityBytes(b.facets);
    for (auto const& face : b.facets)
      bytes.host += CapacityBytes(face.vertices);
  }
}

namespace {

constexpr int density_ghost_cells = surface_ghost_cells;

// Convert valid-box indices to offsets in the grown density component once.
// The device list lives through all MFIter streams and the halo exchange.
void BindShell(MomentFrame::Storage& work, amrex::FabArrayBase const& source,
               std::shared_ptr<MomentGrid const> const& grid,
               OutputMask const& mask, int level, int components) {
  if (work.grid == grid && work.mask == &mask && work.level == level &&
      work.field.nComp() == components)
    return;
  work.field.clear();
  work.field.define(grid->patches, grid->mapping, components,
                    density_ghost_cells);
  std::vector<amrex::Long> offsets;
  work.starts.assign(1, 0);
  work.local_sources.clear();
  work.local_sources.reserve(work.field.local_size());
  for (int patch : work.field.IndexArray()) {
    auto const id = grid->selected_to_original[patch];
    int const local = source.localindex(id);
    AMREX_ALWAYS_ASSERT(local >= 0);
    work.local_sources.push_back(local);
    auto const& valid = grid->patches[patch];
    auto const grown = amrex::grow(valid, density_ghost_cells);
    for (auto const& entry : mask.Entries(level, id))
      offsets.push_back(grown.index(valid.atOffset(entry.offset)));
    work.starts.push_back(offsets.size());
  }
  work.excluded.resize(offsets.size(), amrex::GrowthStrategy::Exact);
  amrex::Gpu::copy(amrex::Gpu::hostToDevice, offsets.begin(), offsets.end(),
                   work.excluded.begin());
  // Each fill overwrites every valid cell, reapplies the density mask and
  // refreshes the same connected ghosts. Uncovered ghosts stay NaN.
  work.field.setVal(std::numeric_limits<double>::quiet_NaN());
  work.grid = grid;
  work.mask = &mask;
  work.level = level;
}

template <int N, class Source>
void FillMomentShell(Source const& solver, OutputMask const& mask,
                     int finest_level, SurfaceSamplingPlan const& plan,
                     MomentCost& cost, MomentFrame::Storage& work) {
  double start = amrex::second();
  constexpr bool direct = std::is_same_v<Source, amrex::MultiFab>;
  auto const& distribution = [&]() -> auto const& {
    if constexpr (direct)
      return solver;
    else
      return solver.DistributionState();
  }();
  BindShell(work, distribution, plan.grid, mask, finest_level, N);
  auto& rho = work.field;
  auto const physical = [&]() {
    if constexpr (direct)
      return nullptr;
    else
      return solver.MakePhysicalPopulationReader();
  }();
  for (amrex::MFIter mfi(rho, false); mfi.isValid(); ++mfi) {
    int const original_local_box = work.local_sources[mfi.LocalIndex()];
    auto const& source = distribution.atLocalIdx(original_local_box);
    auto& shell = rho[mfi];
    auto const output = shell.array();
    if constexpr (direct) {
      auto const& valid = mfi.validbox();
      shell.copy<amrex::RunOn::Device>(source, valid, 0, valid, 0, N);
    } else {
      auto const field = source.const_array();
      amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j,
                                                              int k) noexcept {
        auto const m = physical.ReadMoments(field, original_local_box, i, j, k);
        output(i, j, k) = m.rho;
        if constexpr (N == 4) {
          output(i, j, k, 1) = m.ux;
          output(i, j, k, 2) = m.uy;
          output(i, j, k, 3) = m.uz;
        }
      });
    }
    auto const local = mfi.LocalIndex();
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

std::size_t CentroidBudget::Cache(SurfaceSamplingPlan& plan) {
  if (!remaining)
    remaining = std::min<std::size_t>(
        32u << 20, amrex::Gpu::Device::freeMemAvailable() / 64);
  auto const bytes = CacheCentroids(plan, *remaining);
  *remaining -= bytes;
  return bytes;
}

std::size_t CacheCentroids(SurfaceSamplingPlan& plan, std::size_t budget) {
  std::size_t used = 0;
  SurfaceSamplingPlan::StagingSize staging;
  for (auto& t : plan.tables) {
    if (t.resident || t.weights.empty())
      continue;
    auto index_bytes = std::visit(
        [](auto const& offsets) { return offsets.size() * sizeof(offsets[0]); },
        t.offsets);
    auto bytes = t.starts.size() * sizeof(std::size_t) + index_bytes +
                 t.weights.size() * sizeof(double);
    if (bytes > budget - used) {
      staging.Include(t);
      continue;
    }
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
    used += bytes;
  }
  plan.staging = staging;
  return used;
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
  for (std::size_t i = 0; i < plan.facets.size(); ++i) {
    auto const& box = plan.facets[i];
    for (auto const& facet : box.facets) {
      if (values[0] < 0) {
        auto const& fab = field.atLocalIdx(plan.local_patches[i]);
        auto iv = fab.box().atOffset(int(-values[0]) - 1);
        return support::Location(plan.label, box, facet) +
               " invalid fluid support (" + std::to_string(iv[0]) + "," +
               std::to_string(iv[1]) + "," + std::to_string(iv[2]) + ")";
      }
      for (int c = 0; c < N; ++c)
        if (!std::isfinite(values[c]) || (!c && values[0] <= 0))
          return support::Location(plan.label, box, facet) +
                 " invalid reconstructed field";
      values = values.subspan(N);
    }
  }
  return {};
}
} // namespace

static void BindGrid(std::span<SurfaceSamplingPlan* const> plans,
                     std::vector<int> needed, amrex::BoxArray const& boxes,
                     amrex::DistributionMapping const& mapping) {
  auto grid = std::make_shared<MomentGrid>();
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

  // Reuse the consumed selection for the reverse lookup during binding.
  // The AMReX layout supplies the same local order as the moment MultiFab.
  amrex::FabArrayBase const layout(grid->patches, grid->mapping, 1, 0);
  std::fill(needed.begin(), needed.end(), -1);
  int local = 0;
  for (int patch : layout.IndexArray())
    needed[grid->selected_to_original[patch]] = local++;
  for (auto* plan : plans) {
    plan->grid = grid;
    plan->local_patches.resize(plan->facets.size());
    for (std::size_t i = 0; i < plan->facets.size(); ++i) {
      auto const& box = plan->facets[i];
      int const slot = box.facets.empty() ? -1 : needed[box.box_id];
      AMREX_ALWAYS_ASSERT(box.facets.empty() || slot >= 0);
      plan->local_patches[i] = slot;
    }
  }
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
      for (int i : plan->grid->selected_to_original)
        needed[i] = 1;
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
  AMREX_ALWAYS_ASSERT(prepared->size() == plan.facets.size());
  plan.tables.reserve(prepared->size());
  for (auto& table : *prepared) {
    auto const count = table.starts.size() - 1;
    plan.local_facets += count;
    plan.largest_block = std::max(plan.largest_block, count);
    plan.staging.Include(table);
    plan.tables.push_back({std::move(table), {}});
  }
  return plan;
}

template <int N>
static std::span<double const>
SampleFields(int step, MomentFrame::Storage& work,
             SurfaceSamplingPlan const& plan, MomentCost& cost) {
  double start = amrex::second();
  auto const& local = plan.facets;
  auto const total = N * plan.local_facets;
  // Keep whole boxes together. Each side needs at most 32 KiB or the
  // largest single box, whichever is greater. Never resize in flight.
  auto const capacity =
      std::max(std::min<std::size_t>(4096, total), N * plan.largest_block);
  // A single readback stays valid until the next sample on this frame.
  bool const multiple_batches = total > capacity;
  if (multiple_batches)
    work.samples.resize(total);
  auto grow = [](auto& dst, std::size_t size) {
    if (dst.size() < size) {
      dst.clear();
      dst.resize(size, amrex::GrowthStrategy::Exact);
    }
  };
  auto const& sizes = plan.staging;
  grow(work.staging.starts, sizes.starts);
  grow(work.staging.offsets, sizes.offsets);
  grow(work.staging.narrow, sizes.narrow);
  grow(work.staging.weights, std::max(sizes.offsets, sizes.narrow));
  grow(work.device, capacity);
  grow(work.host, capacity);

  std::size_t offset = 0, used = 0;
  auto flush = [&]() {
    if (!used)
      return;
    amrex::Gpu::copyAsync(amrex::Gpu::deviceToHost, work.device.begin(),
                          work.device.begin() + used, work.host.begin());
    amrex::Gpu::streamSynchronize();
    if (multiple_batches)
      std::copy_n(work.host.begin(), used, work.samples.data() + offset);
    offset += used;
    used = 0;
  };
  for (std::size_t i = 0; i < local.size(); ++i) {
    auto const count = N * local[i].facets.size();
    if (!count)
      continue;
    if (count > capacity - used)
      flush();
    auto const& fab = work.field.atLocalIdx(plan.local_patches[i]);
    SubmitCentroids<N>(fab, int(local[i].facets.size()), plan.tables[i],
                       work.staging, work.device.data() + used);
    used += count;
  }
  flush();
  AMREX_ALWAYS_ASSERT(offset == total);
  std::span<double const> samples(
      multiple_batches ? work.samples.data() : work.host.data(), total);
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
      work.grid != plan.grid || work.mask != &mask || work.level != level) {
    FillMomentShell<4>(finest, mask, level, plan, cost, work);
    work.owner = &finest;
    work.step = finest.Step();
  }
  return SampleFields<4>(finest.Step(), work, plan, cost);
}
} // namespace lbm3d
