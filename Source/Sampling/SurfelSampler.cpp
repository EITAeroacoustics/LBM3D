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
#include <utility>
#include <vector>

namespace lbm3d {

struct MomentGrid {
  amrex::BoxArray patches;
  amrex::DistributionMapping mapping;
  std::vector<int> selected_to_original, original_to_selected;
};

struct DeviceCentroids {
  amrex::Gpu::DeviceVector<std::size_t> starts;
  // Reuse both capacities when a frame alternates small and large patches.
  amrex::Gpu::DeviceVector<int> offsets;
  amrex::Gpu::DeviceVector<std::uint16_t> narrow;
  bool compact = false;
  amrex::Gpu::DeviceVector<double> weights;
  void Load(CentroidTable const& table, amrex::GrowthStrategy growth) {
    auto upload = [growth](auto const& src, auto& dst) {
      dst.resize(src.size(), growth);
      amrex::Gpu::copy(amrex::Gpu::hostToDevice, src.begin(), src.end(),
                       dst.begin());
    };
    upload(table.starts, starts);
    auto short_indices =
        std::get_if<std::vector<std::uint16_t>>(&table.offsets);
    compact = short_indices != nullptr;
    if (compact)
      upload(*short_indices, narrow);
    else
      upload(std::get<std::vector<int>>(table.offsets), offsets);
    upload(table.weights, weights);
  }
};

struct MomentFrame::Storage {
  amrex::MultiFab field;
  std::shared_ptr<MomentGrid const> grid;
  LBM3D const* owner = nullptr;
  int step = -1;
  OutputMask const* mask = nullptr;
  int level = -1;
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
  for (int i = 0; i < work.field.local_size(); ++i)
    bytes.device += work.field.atLocalIdx(i).nBytes();
  bytes.pinned += CapacityBytes(work.host);
  bytes.host +=
      CapacityBytes(work.starts, work.samples, plan.tables, plan.facets);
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
void BindShell(MomentFrame::Storage& work,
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
  for (int patch : work.field.IndexArray()) {
    auto const id = grid->selected_to_original[patch];
    auto const& valid = grid->patches[patch];
    auto const grown = amrex::grow(valid, density_ghost_cells);
    for (auto const& entry : mask.Entries(level, id))
      offsets.push_back(grown.index(valid.atOffset(entry.offset)));
    work.starts.push_back(offsets.size());
  }
  work.excluded.resize(offsets.size(), amrex::GrowthStrategy::Exact);
  amrex::Gpu::copy(amrex::Gpu::hostToDevice, offsets.begin(), offsets.end(),
                   work.excluded.begin());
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
  BindShell(work, plan.grid, mask, finest_level, N);
  auto const& selected_to_original = plan.grid->selected_to_original;
  auto& rho = work.field;
  rho.setVal(std::numeric_limits<double>::quiet_NaN());
  auto const physical = [&]() {
    if constexpr (direct)
      return nullptr;
    else
      return solver.MakePhysicalPopulationReader();
  }();
  auto const original_arrays = distribution.const_arrays();
  for (amrex::MFIter mfi(rho, false); mfi.isValid(); ++mfi) {
    int const original_box = selected_to_original[mfi.index()];
    int const original_local_box = distribution.localindex(original_box);
    auto const field = original_arrays[original_local_box];
    auto const output = rho[mfi].array();
    if constexpr (direct) {
      amrex::ParallelFor(mfi.validbox(),
                         [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                           for (int n = 0; n < N; ++n)
                             output(i, j, k, n) = field(i, j, k, n);
                         });
    } else {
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
      auto* values = rho[mfi].dataPtr();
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
  for (auto& t : plan.tables) {
    auto index_bytes = std::visit(
        [](auto const& offsets) { return offsets.size() * sizeof(offsets[0]); },
        t.offsets);
    auto bytes = t.starts.size() * sizeof(std::size_t) + index_bytes +
                 t.weights.size() * sizeof(double);
    if (t.resident || t.weights.empty() || bytes > budget - used)
      continue;
    auto table = std::make_shared<DeviceCentroids>();
    // Static device capacities must fit the declared CSR budget.
    table->Load(t, amrex::GrowthStrategy::Exact);
    t.resident = std::move(table);
    // Upload is synchronous. Release the host CSR only for resident tables.
    decltype(t.starts){}.swap(t.starts);
    t.offsets.emplace<std::vector<int>>();
    decltype(t.weights){}.swap(t.weights);
    used += bytes;
  }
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
void SampleCentroids(amrex::MultiFab const& density, int selected,
                     CentroidTable const& table, SurfelBoxData const& box,
                     std::string const& name, std::string& error,
                     MomentFrame::Storage& work, double* result) {
  int n = int(box.facets.size());
  if (!table.resident)
    work.staging.Load(table, amrex::GrowthStrategy::Poisson);
  auto const& device_table = table.resident ? *table.resident : work.staging;
  auto const* s = device_table.starts.data();
  auto const* w = device_table.weights.data();
  auto const& fab = density[selected];
  auto const* field = fab.dataPtr();
  auto stride = fab.box().numPts();
  auto& device = work.device;
  device.resize(N * n);
  auto* out = device.data();
  if (device_table.compact)
    Reconstruct<N>(n, out, field, stride, device_table.narrow.data(), w, s);
  else
    Reconstruct<N>(n, out, field, stride, device_table.offsets.data(), w, s);
  auto& host = work.host;
  host.resize(device.size());
  amrex::Gpu::copy(amrex::Gpu::deviceToHost, device.begin(), device.end(),
                   host.begin());
  // Gpu::copy above blocks until the host range is ready.
  for (int i = 0; i < n && error.empty(); ++i) {
    if (host[N * i] < 0) {
      auto iv = fab.box().atOffset(int(-host[N * i]) - 1);
      error = support::Location(name, box, box.facets[i]) +
              " invalid fluid support (" + std::to_string(iv[0]) + "," +
              std::to_string(iv[1]) + "," + std::to_string(iv[2]) + ")";
    } else {
      for (int c = 0; c < N; ++c)
        if (!std::isfinite(host[N * i + c]) || (!c && host[N * i] <= 0))
          error = support::Location(name, box, box.facets[i]) +
                  " invalid reconstructed field";
    }
  }
  std::copy(host.begin(), host.end(), result);
}
} // namespace

static std::shared_ptr<MomentGrid const>
MakeGrid(std::vector<int> const& needed, amrex::BoxArray const& boxes,
         amrex::DistributionMapping const& mapping) {
  auto grid = std::make_shared<MomentGrid>();
  amrex::BoxList selected;
  amrex::Vector<int> owners;
  grid->original_to_selected.assign(boxes.size(), -1);
  for (int i = 0; i < boxes.size(); ++i)
    if (needed[i]) {
      grid->original_to_selected[i] = int(owners.size());
      grid->selected_to_original.push_back(i);
      selected.push_back(boxes[i]);
      owners.push_back(mapping[i]);
    }
  grid->patches = amrex::BoxArray(std::move(selected));
  grid->mapping = amrex::DistributionMapping(std::move(owners));
  return grid;
}

void ShareMomentGrid(std::vector<SurfaceSamplingPlan*> const& plans,
                     amrex::BoxArray const& boxes,
                     amrex::DistributionMapping const& mapping) {
  if (plans.size() < 2)
    return;
  std::vector<int> needed(boxes.size());
  for (auto plan : plans)
    for (int i : plan->grid->selected_to_original)
      needed[i] = 1;
  auto grid = MakeGrid(needed, boxes, mapping);
  for (auto plan : plans)
    plan->grid = grid;
}

SurfaceSamplingPlan MakeSurfaceSamplingPlan(
    amrex::Geometry const& geom, amrex::BoxArray const& boxes,
    amrex::DistributionMapping const& mapping, OutputMask const& mask,
    int level, std::vector<SurfelBoxData> facets, std::string label,
    std::vector<SurfelBoxData> const* all_bodies, SupportSearch search,
    std::optional<std::vector<SurfaceStencil>> prepared) {
  SurfaceSamplingPlan plan;
  plan.label = std::move(label) + " level=" + std::to_string(level);
  plan.facets = std::move(facets);
  auto layout = support::NeededBoxes(boxes, plan.facets, !prepared);
  plan.grid = MakeGrid(layout.needed, boxes, mapping);
  if (!prepared) {
    std::string error;
    prepared = support::Build(geom, boxes, mapping, mask, level, plan.facets,
                              plan.label, all_bodies, search, layout, error);
    support::CheckRanks(error);
  }
  AMREX_ALWAYS_ASSERT(prepared->size() == plan.facets.size());
  plan.tables.reserve(prepared->size());
  for (auto& table : *prepared) {
    plan.local_facets += table.starts.size() - 1;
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
  auto& samples = work.samples;
  std::string error;
  samples.resize(N * plan.local_facets);
  std::size_t offset = 0;
  for (std::size_t i = 0; i < local.size(); ++i) {
    if (local[i].facets.empty())
      continue;
    int patch = plan.grid->original_to_selected[local[i].box_id];
    SampleCentroids<N>(work.field, patch, plan.tables[i], local[i], plan.label,
                       error, work, samples.data() + offset);
    offset += N * local[i].facets.size();
  }
  AMREX_ALWAYS_ASSERT(offset == samples.size());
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
