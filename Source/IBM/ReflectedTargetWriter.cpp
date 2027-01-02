#include "LocalBoxJobs.H"
#include <AMReX_BLProfiler.H>
#include "ReflectedTargetWriter.H"

#include "PostCollisionCellSampler.H"
#include "ReflectedSampleIndex.H"
#include "ReflectedTargetRows.H"
#include "ReflectedTargetRoutes.H"

#include <D3Q19.H>

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_Math.H>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace lbm3d::ibm {

ReflectedTargetWriter::ReflectedTargetWriter(
    ReflectedTargetRows const& rows,
    std::vector<case_io::CellIndex> const& sample_cells,
    DistributionFab const& distribution, std::size_t route_count)
    : ReflectedTargetWriter(rows, detail::ReflectedSampleIndex(sample_cells),
                            distribution, route_count) {}

ReflectedTargetWriter::ReflectedTargetWriter(
    ReflectedTargetRows const& rows,
    detail::ReflectedSampleIndex const& sample_cells,
    DistributionFab const& distribution, std::size_t route_count, Samples mode,
    ReflectedTargetRoutes* extra)
    : m_mode(mode) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      route_count <= std::size_t(std::numeric_limits<int>::max()) &&
          sample_cells.size() <= std::size_t(std::numeric_limits<int>::max()),
      "Too many reflected routes or cells for GPU slot indices.");
  // Both AA phases are ordered by storage slot. Several physical targets
  // may share a slot cell, with a separate job for each component.
  auto const& targets = rows.Rows();
  auto starts_cell = [&](std::size_t i) {
    return i == 0 || targets[i].slot_cell != targets[i - 1].slot_cell;
  };
  std::size_t groups = 0;
  std::size_t implicit_count = 0;
  for (std::size_t i = 0; i < targets.size(); ++i) {
    groups += starts_cell(i);
    implicit_count += targets[i].has_implicit_predecessor;
  }

  detail::LocalBoxJobs order(distribution, targets.size(), groups);
  std::vector<ImplicitRequest> requests;
  requests.reserve(implicit_count);
  case_io::CellIndex previous{};
  detail::ReflectedSampleIndex::Match match;
  std::size_t cursor = 0;
  for (std::size_t i = 0; i < targets.size(); ++i) {
    auto const& row = targets[i];
    bool const first = starts_cell(i);
    if (first)
      match = sample_cells.MatchSlot(row.slot_cell, cursor);
    bool const local = !first || order.Add(row.slot_cell, match.grid);
    if (!first)
      order.RepeatCell();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        local && row.first_route >= 0 && row.end_route >= row.first_route &&
            std::size_t(row.end_route) <= route_count,
        "Reflected target row must own one valid AA slot and route range.");
    if (row.has_implicit_predecessor) {
      auto const& cell = row.implicit_predecessor_cell;
      // Even predecessors are the AA slot cells already matched above.
      // Odd predecessors and standalone inputs can require a separate lookup.
      int slot = match.sample;
      if (slot < 0 || cell != row.slot_cell)
        slot = !requests.empty() && previous == cell
                   ? requests.back().sample_index
                   : sample_cells.Find(cell);
      requests.push_back({slot, row.outgoing_direction});
      previous = cell;
    }
  }
  static_assert(d3q19::ndir - 1 <= std::numeric_limits<unsigned char>::max());
  // Error addresses are cold. Share them across directions of one sample,
  // but never allocate the full gather for a sparse set of predecessors.
  std::vector<case_io::CellIndex> failure_cells(
      std::min(sample_cells.size(), implicit_count));
  // Upload visits input rows in order, including the first missing sample.
  int next_request = 0;
  auto build_slot = [&](SlotJob& job, std::size_t index, int local) {
    auto const& row = targets[index];
    job.slot_cell = row.slot_cell;
    job.local_box = local;
    job.slot_component = static_cast<unsigned char>(row.slot_component);
    job.first_route = row.first_route;
    job.end_route = row.end_route;
    job.implicit_volume = row.implicit_volume;
    job.target_volume = row.target_volume;
    if (row.has_implicit_predecessor) {
      auto const& request = requests[next_request];
      if (request.sample_index < 0)
        throw std::out_of_range("Missing implicit reflected sample cell.");
      int const key = sample_cells.size() <= implicit_count
                          ? request.sample_index
                          : next_request;
      failure_cells[key] = row.implicit_predecessor_cell;
      job.implicit_direction = static_cast<unsigned char>(request.direction);
      job.implicit_sample_index =
          mode == Samples::Borrow ? request.sample_index : next_request;
      ++next_request;
    }
  };
  // Only the destination changes. Both builders still consume routes and
  // implicit requests in their original order, including the first failure.
  order.OrderByCell(targets.size(), [&](std::size_t i) -> auto const& {
    return targets[i].slot_cell;
  });
  if (extra) {
    // The range for corrective mass travels with its complete slot job.
    auto const routes = extra->TargetRoutes();
    std::size_t k = 0;
    auto build_range = [&](ReturnRange& span, std::size_t i, int) {
      auto const& t = targets[i];
      span.first = int(k);
      while (k < routes.size()) {
        auto const& r = routes[k];
        if (r.slot_cell != t.slot_cell || r.slot_component != t.slot_component)
          break;
        AMREX_ALWAYS_ASSERT(r.target_cell == t.target_cell &&
                            r.outgoing_direction == t.outgoing_direction);
        ++k;
      }
      span.end = int(k);
    };
    m_target_boxes = order.UploadPair(m_jobs, m_return, starts_cell, build_slot,
                                      build_range);
    AMREX_ALWAYS_ASSERT(k == routes.size() && m_return.size() == m_jobs.size());
    extra->ReleaseHostTargets();
    extra->ReleaseRouteRecords();
  } else {
    m_target_boxes = order.Upload(m_jobs, starts_cell, build_slot);
  }
  if (!rows.Blocked().empty()) {
    auto const& blocked = rows.Blocked();
    detail::LocalBoxJobs solid(distribution, blocked.size());
    for (auto const& v : blocked)
      AMREX_ALWAYS_ASSERT(solid.Add(v.slot));
    solid.Upload(m_blocked, [&](auto& job, auto i, int local) {
      job = {blocked[i].slot, local, blocked[i].component};
    });
  }
  m_device_requests.Upload(requests);
  m_failure_cells.Upload(failure_cells);
  m_route_count = route_count;
  m_sample_count = sample_cells.size();
  if (!requests.empty())
    m_first_failure.Define();
  if (mode == Samples::Snapshot)
    m_implicit_values.resize(requests.size(), amrex::GrowthStrategy::Exact);
}

void ReflectedTargetWriter::PrepareImplicit(
    amrex::Gpu::DeviceVector<PostCollisionCellValues> const& cell_values) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      cell_values.size() == m_sample_count,
      "Reflected target input must match its static row plan.");
  m_borrowed = nullptr;
  int const count = static_cast<int>(m_device_requests.size());
  if (!count) {
    // Complete RouteDevice's staged receives even without implicit reads.
    amrex::Gpu::streamSynchronize();
    return;
  }
  auto const* samples = cell_values.data();
  auto* implicit =
      m_mode == Samples::Snapshot ? m_implicit_values.data() : nullptr;
  auto* first_failure = m_first_failure.Reset(count);
  m_device_requests.Submit(
      [=] AMREX_GPU_DEVICE(ImplicitRequest const& request, int i) noexcept {
        double const population =
            samples[request.sample_index].populations[request.direction];
        if (!amrex::Math::isfinite(population) || population < 0.0) {
          amrex::Gpu::Atomic::Min(first_failure, i);
        }
        if (implicit)
          implicit[i] = population;
      });
  int const index = m_first_failure.Finish();
  if (index != count) {
    // Keep first-failure ordering by request even for a shared address.
    AMREX_ALWAYS_ASSERT(index >= 0 && index < count);
    auto const* failed = m_device_requests.data() + index;
    ImplicitRequest request;
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, failed, failed + 1, &request);
    int const key = m_sample_count <= m_device_requests.size()
                        ? request.sample_index
                        : index;
    auto const* address = m_failure_cells.data() + key;
    case_io::CellIndex cell;
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, address, address + 1, &cell);
    throw std::runtime_error(
        "Invalid postcollision implicit predecessor population at cell=(" +
        std::to_string(cell[0]) + "," + std::to_string(cell[1]) + "," +
        std::to_string(cell[2]) + ") q=" + std::to_string(request.direction) +
        "; check the previous AA step and its boundary or Surfel inputs.");
  }
  if (m_mode == Samples::Borrow)
    m_borrowed = cell_values.data();
}

namespace {
// D3Q19 validates equal weights for opposite directions, so both AA phases
// can index the same table by output slot. Pass it once per kernel launch.
auto const rest_weights = lbm3d::detail::MakePopulationStencil().weights;

AMREX_GPU_DEVICE AMREX_FORCE_INLINE double
RowMass(ReflectedTargetWriter::SlotJob const& job,
        double const* implicit_values, PostCollisionCellValues const* samples,
        RoutedMassView route_masses) noexcept {
  double mass = 0.0;
  if (job.implicit_sample_index >= 0) {
    int const slot = job.implicit_sample_index;
    double const value = samples
                             ? samples[slot].populations[job.implicit_direction]
                             : implicit_values[slot];
    mass = job.implicit_volume * value;
  }
  for (int route = job.first_route; route < job.end_route; ++route) {
    mass += route_masses[route];
  }

  return mass;
}
} // namespace
void ReflectedTargetWriter::Apply(DistributionFab& state,
                                  RoutedMassView route_masses,
                                  RoutedMassView const* correction) {
  BL_PROFILE("LBM.ReflectedTargetWriter::Apply");
  AMREX_ALWAYS_ASSERT(route_masses.size == m_route_count);
  auto const* implicit_values = m_implicit_values.data();
  auto const* samples = m_borrowed;
  AMREX_ALWAYS_ASSERT(m_mode == Samples::Snapshot ||
                      m_device_requests.empty() || samples);
  if (!m_blocked.empty()) {
    // Homogeneous rest inflow for the solid side of an impermeable
    // stationary boundary. Slot ownership and parity are already resolved.
    // No velocity is read, and no physical fluid population is replaced.
    auto const fields = state.arrays();
    auto const weights = rest_weights;
    m_blocked.Submit([=] AMREX_GPU_DEVICE(SolidSlot const& job, int) noexcept {
      auto const w = weights[job.component];
      auto const& c = job.cell;
      fields[job.local](c[0], c[1], c[2], job.component) =
          EncodePopulation(w, w);
    });
  }
  if (!m_jobs.empty()) {
    auto const fields = state.arrays();
    auto const weights = rest_weights;
    auto const* ids = correction ? m_return.data() : nullptr;
    auto const extra = correction ? *correction : RoutedMassView{};
    AMREX_ALWAYS_ASSERT(!correction || m_return.size() == m_jobs.size());
    m_jobs.Submit([=] AMREX_GPU_DEVICE(SlotJob const& job, int i) noexcept {
      double mass = RowMass(job, implicit_values, samples, route_masses);
      if (ids)
        for (int j = ids[i].first; j < ids[i].end; ++j)
          mass += extra[j];
      auto const stored = EncodePopulation(mass / job.target_volume,
                                           weights[job.slot_component]);
      fields[job.local_box](job.slot_cell[0], job.slot_cell[1],
                            job.slot_cell[2], job.slot_component) = stored;
    });
  }
  amrex::Gpu::streamSynchronizeAll();
  m_borrowed = nullptr;
}

} // namespace lbm3d::ibm
