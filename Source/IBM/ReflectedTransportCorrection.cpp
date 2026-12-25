#include <AMReX_BLProfiler.H>
#include "ReflectedTransportCorrection.H"
#include <MpiProfile.H>

#include "ReflectedPopulationGather.H"
#include "ReflectedPopulationGpu.H"
#include "ReflectedSampleIndex.H"
#include "ReflectedStorage.H"
#include "ReflectedTargetRoutes.H"
#include "ReflectedTargetRows.H"
#include "ReflectedTargetWriter.H"

#include <D3Q19.H>
#include <BlockCellLookup.H>
#include <GridQuery.H>
#include <PhysicalPopulations.H>
#include <SurfelData.H>

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParallelDescriptor.H>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <iterator>
#include <map>
#include <memory>

#include <unordered_map>
#include <utility>
#include <vector>

namespace lbm3d::ibm {
namespace {

using CellIndex = case_io::CellIndex;

// Peers can already be waiting in a sample, mass or halo exchange. A vote
// here would not reach them. Bypass configurable AMReX error handlers.
void AbortParallelReflection(bool old_step_even, char const* reason) {
  namespace pd = amrex::ParallelDescriptor;
  if (pd::NProcs() == 1)
    return;
  std::fprintf(stderr, "Reflected transport rank=%d old_step=%s: %s\n",
               pd::MyProc(), old_step_even ? "even" : "odd", reason);
  std::fflush(stderr);
  pd::Abort(EXIT_FAILURE, false);
  std::abort();
}

std::array<double, 3>
ComputeEbSurfaceCenter(std::vector<case_io::EbBlock> const& local_boxes,
                       amrex::Geometry const& geometry) {
  // Form the fixed torque origin once. Many positive area moments far
  // from the origin can lose several cell-scaled ulps in a plain sum.
  // Compensate locally in FP64 without changing the traversal or MPI count.
  double area_and_moments[4]{}, correction[4]{};
  auto accumulate = [&](int i, double term) {
    double const increment = term - correction[i];
    double const next = area_and_moments[i] + increment;
    correction[i] = (next - area_and_moments[i]) - increment;
    area_and_moments[i] = next;
  };
  for (auto const& box : local_boxes) {
    for (auto const& boundary : box.boundaries) {
      accumulate(0, boundary.area);
      for (int axis = 0; axis < 3; ++axis) {
        int const relative =
            boundary.cell[axis] - geometry.Domain().smallEnd(axis);
        double const lower = geometry.LoEdge(relative, axis);
        accumulate(axis + 1, boundary.area * (lower + boundary.centroid[axis]));
      }
    }
  }
  amrex::ParallelDescriptor::ReduceRealSum(area_and_moments, 4);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(area_and_moments[0] > 0.0,
                                   "EB2 surface has no positive area.");
  return {area_and_moments[1] / area_and_moments[0],
          area_and_moments[2] / area_and_moments[0],
          area_and_moments[3] / area_and_moments[0]};
}

// The linear reconstruction is defined in the departure cell. Arrival
// moments describe the target partition and must never enter this integral.
// Keep paths separate until the GPU has evaluated the positivity limiter.
void AppendEbSources(case_io::EbTransportCell const& cell,
                     amrex::Geometry const& geometry,
                     std::vector<case_io::TransportSourceData>& sources) {
  for (int q = 1; q < d3q19::ndir; ++q) {
    auto const& direction = cell.directions[q];
    if (direction.routes.empty())
      continue;
    auto& source = sources.emplace_back();
    source.source_cell = cell.source;
    source.incoming_direction = q;
    source.fluid = cell.fluid;
    source.hit = direction.impulse_support;
    source.hit_second_moment = direction.impulse_second;
    source.targets.reserve(direction.routes.size());
    case_io::Point3 total{}, odd{};
    for (auto const& route : direction.routes) {
      bool const reverses = route.reflections % 2 != 0;
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          route.outgoing_direction == (reverses ? d3q19::opposite[q] : q),
          "EB2 route direction disagrees with its reflection count.");
      source.targets.push_back(
          {route.target, route.outgoing_direction, route.departure});
      for (int d = 0; d < 3; ++d) {
        total[d] += route.departure.first_moment[d];
        if (reverses)
          odd[d] += route.departure.first_moment[d];
      }
    }
    for (int d = 0; d < 3; ++d) {
      double const tolerance = 64 * std::numeric_limits<double>::epsilon() *
                               (direction.routes.size() + 1) *
                               cell.fluid.volume * geometry.CellSize(d);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          std::abs(total[d] - cell.fluid.first_moment[d]) <= tolerance &&
              std::abs(odd[d] - source.hit.first_moment[d]) <= tolerance,
          "EB2 departure or odd reflection moment does not close.");
    }
  }
}

} // namespace

detail::LocalReflectedSources::LocalReflectedSources(
    std::vector<case_io::EbBlock>&& transport_boxes,
    std::vector<case_io::TransportSourceData>& sources,
    std::vector<case_io::GradientStencilData>& gradients,
    amrex::BoxArray const& layout, amrex::DistributionMapping const& owners,
    amrex::Geometry const& geometry)
    : records(sources), boxes(layout), mapping(owners), ordered(true) {
  AMREX_ALWAYS_ASSERT(sources.empty() && gradients.empty());
  int const my_rank = amrex::ParallelDescriptor::MyProc();
  grid::BlockCellLookup lookup(boxes);
  std::size_t directions = 0, stencils = 0, paths = 0;
  for (auto const& box : transport_boxes) {
    stencils += box.gradients.size();
    lookup.Bind(box.box_id);
    for (auto const& cell : box.sources) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          lookup.FindOwner(cell.source, mapping) == my_rank,
          "Reflected source must belong to its current MPI rank.");
      for (int q = 1; q < d3q19::ndir; ++q) {
        auto const count = cell.directions[q].routes.size();
        if (count) {
          CountPaths(paths, count);
          ++directions;
        }
      }
    }
  }
  sources.reserve(directions);
  gradients.reserve(stencils);
  for (auto& box : transport_boxes) {
    for (auto const& cell : box.sources)
      AppendEbSources(cell, geometry, sources);
    gradients.insert(gradients.end(),
                     std::make_move_iterator(box.gradients.begin()),
                     std::make_move_iterator(box.gradients.end()));
    box = {};
  }
  std::vector<case_io::EbBlock>().swap(transport_boxes);
  detail::OrderReflectedSources(sources);
}

struct ReflectedTransportCorrection::Impl {
  Impl(std::vector<case_io::EbBlock> transport_boxes,
       std::vector<SurfelBoxData> const& surfel_boxes,
       amrex::BoxArray const& boxes, amrex::DistributionMapping const& mapping,
       amrex::Geometry const& geometry, bool record_loads)
      : geometry(geometry), route_boxes(boxes), route_mapping(mapping),
        collect_loads(record_loads) {
    BL_PROFILE("LBM.ReflectedTransportCorrection::Plan");
    auto const layout_error =
        grid::CellLayoutError(boxes, mapping, &geometry.Domain());
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(layout_error.empty(),
                                     "Reflected transport: " + layout_error);
    moment_center = ComputeEbSurfaceCenter(transport_boxes, geometry);
    detail::LocalReflectedSources const local(std::move(transport_boxes),
                                              sources, gradients, boxes,
                                              mapping, geometry);
    even_routes = std::make_unique<ReflectedTargetRoutes>(local, geometry, true,
                                                          &exchange_workspace);
    std::map<CellIndex, ReflectedPopulationGather::DirectionMask> source_masks;
    {
      BL_PROFILE("LBM.ReflectedTransportCorrection::Rows");
      ReflectedRowInputs inputs(local, surfel_boxes, *even_routes);
      auto const candidates = inputs.BaseCandidates(geometry, boxes);
      even_rows = std::make_unique<ReflectedTargetRows>(
          inputs, *even_routes, boxes, mapping, geometry, true, candidates);
      even_routes->ReleaseHostTargets();
      odd_routes = std::make_unique<ReflectedTargetRoutes>(
          *even_routes, boxes, mapping, geometry, exchange_workspace);
      odd_rows = std::make_unique<ReflectedTargetRows>(
          inputs, *odd_routes, boxes, mapping, geometry, false, candidates);
      odd_routes->ReleaseHostTargets();
      source_masks = std::move(inputs.source_masks);
    }
    // Keep the source masks immutable while expanding the gradient stencil.
    // Both phases share one cell index, even when only the odd step needs it.
    struct Masks {
      ReflectedPopulationGather::DirectionMask common, odd;
    };
    std::unordered_map<CellIndex, Masks, ReflectedRowInputs::FluidCellHash>
        requests;
    requests.reserve(source_masks.size());
    for (auto const& [cell, directions] : source_masks)
      requests[cell].common = directions;
    for (auto const& gradient : gradients) {
      auto const directions = source_masks.at(gradient.source_cell);
      for (auto const& neighbor : gradient.neighbors)
        requests[neighbor.cell].common.Merge(directions);
    }
    source_masks.clear();
    for (auto const& row : even_rows->Rows())
      if (row.has_implicit_predecessor)
        requests[row.implicit_predecessor_cell].common.Add(
            row.outgoing_direction);
    for (auto const& row : odd_rows->Rows())
      if (row.has_implicit_predecessor)
        requests[row.implicit_predecessor_cell].odd.Add(row.outgoing_direction);

    // Gather sorts the unique cells before assigning sample indices.
    needed_values.reserve(requests.size());
    for (auto const& [cell, masks] : requests) {
      auto& request = needed_values.emplace_back(cell, masks.common);
      request.additional_odd = masks.odd;
    }
  }

  void Initialize(DistributionFab const& distribution) {
    // Both AA phases were routed for these owners before the field existed.
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        distribution.boxArray() == route_boxes &&
            distribution.DistributionMap() == route_mapping,
        "Reflected transport field layout must match the planned routes.");
    std::vector<int> cell_grids;
    gather = std::make_unique<ReflectedPopulationGather>(
        distribution, std::move(needed_values),
        ReflectedPopulationGather::LocalValues::Requested, &exchange_workspace,
        &cell_grids);
    {
      detail::ReflectedSampleIndex const samples(gather->Cells(), cell_grids);
      // Both phases bind the same canonical sequence. Verify it as the
      // GPU job outputs are numbered, before releasing the route records.
      gpu = std::make_unique<ReflectedPopulationGpu>(
          std::move(sources), std::move(gradients), samples,
          odd_routes->SourceRoutes(),
          ReflectedPopulationGpu::SourceOrder::Canonical);
      if (collect_loads)
        gpu->ReserveLoads();
      even_routes->ReleaseRouteRecords();
      odd_routes->ReleaseRouteRecords();
      even_writer = std::make_unique<ReflectedTargetWriter>(
          *even_rows, samples, distribution, even_routes->TargetCount(),
          ReflectedTargetWriter::Samples::Borrow);
      even_rows.reset();
      odd_writer = std::make_unique<ReflectedTargetWriter>(
          *odd_rows, samples, distribution, odd_routes->TargetCount(),
          ReflectedTargetWriter::Samples::Borrow);
      odd_rows.reset();
    }
    gather->ReleaseCellMetadata();
  }

  std::vector<double> body_loads;
  void AccumulateLoad() {
    ReflectedBodyLoad const load =
        gpu->ReduceBodyLoad(geometry, moment_center, body_loads);
    for (int axis = 0; axis < 3; ++axis) {
      accumulated_body_impulse[axis] += load.impulse[axis];
      accumulated_body_torque_impulse[axis] += load.torque_impulse[axis];
    }
  }

  amrex::Geometry geometry;
  amrex::BoxArray route_boxes;
  amrex::DistributionMapping route_mapping;
  bool collect_loads;
  std::array<double, 3> moment_center{};
  std::vector<case_io::TransportSourceData> sources;
  std::vector<case_io::GradientStencilData> gradients;
  std::vector<ReflectedPopulationGather::DirectionRequest> needed_values;
  // Gather completes host transfers and unpacks on the route stream.
  // Apply consumes routed masses before the next gather reuses this storage.
  lbm3d::detail::ExchangeStaging<double> exchange_workspace;
  std::unique_ptr<ReflectedTargetRoutes> even_routes;
  std::unique_ptr<ReflectedTargetRoutes> odd_routes;
  std::unique_ptr<ReflectedTargetRows> even_rows;
  std::unique_ptr<ReflectedTargetRows> odd_rows;
  std::unique_ptr<ReflectedPopulationGather> gather;
  std::unique_ptr<ReflectedPopulationGpu> gpu;
  std::unique_ptr<ReflectedTargetWriter> even_writer;
  std::unique_ptr<ReflectedTargetWriter> odd_writer;
  std::array<double, 3> accumulated_body_impulse{};
  std::array<double, 3> accumulated_body_torque_impulse{};
  RoutedMassView prepared_masses;
  bool prepared_even = false;
  bool prepared = false;
};

ReflectedTransportCorrection::ReflectedTransportCorrection(
    std::vector<case_io::EbBlock> local_transport_boxes,
    std::vector<SurfelBoxData> const& local_surfel_boxes,
    amrex::BoxArray const& boxes, amrex::DistributionMapping const& mapping,
    amrex::Geometry const& geometry, bool collect_loads)
    : m_impl(std::make_unique<Impl>(std::move(local_transport_boxes),
                                    local_surfel_boxes, boxes, mapping,
                                    geometry, collect_loads)) {}

ReflectedTransportCorrection::~ReflectedTransportCorrection() = default;

void ReflectedTransportCorrection::Initialize(
    DistributionFab const& distribution) {
  BL_PROFILE("LBM.ReflectedTransportCorrection::Initialize");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !m_impl->gather, "Reflected transport was already initialized.");
  m_impl->Initialize(distribution);
}

ReflectedTransportCorrection::LocalStorage
ReflectedTransportCorrection::StorageBytes() const {
  auto const& state = *m_impl;
  AMREX_ALWAYS_ASSERT(state.odd_writer);
  detail::ReflectedStorage bytes;
  bytes.host += detail::PayloadBytes(state.body_loads);
  state.gather->AddStorage(bytes);
  state.gpu->AddStorage(bytes);
  bytes.device += state.exchange_workspace.DeviceBytes();
  bytes.pinned += state.exchange_workspace.PinnedBytes();
  state.even_routes->AddStorage(bytes);
  state.odd_routes->AddStorage(bytes);
  state.even_writer->AddStorage(bytes);
  state.odd_writer->AddStorage(bytes);
  return {bytes.host, bytes.device, bytes.pinned};
}

bool ReflectedTransportCorrection::AllowsOddCollisionSplit() const {
  // The fixed writer consumes prepared masses only after reverse scatter.
  return true;
}

void ReflectedTransportCorrection::Prepare(
    DistributionFab const&, PhysicalPopulationReader const& physical,
    amrex::Real tau, bool old_step_even) try {
  BL_PROFILE("LBM.ReflectedTransportCorrection::Prepare");
  auto& state = *m_impl;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !state.prepared, "Reflected transport correction was prepared twice.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      state.gather, "Initialize reflected transport before its first step.");
  auto const& samples = [&]() -> auto const& {
    profile::HostTimer const timer(&profile::Metrics::gather_s);
    return state.gather->Gather(physical, tau, old_step_even);
  }();
  if (auto* stats = profile::current) {
    stats->sources += state.gpu->Sources().size();
    stats->ibm_source_storage_bytes = state.gpu->SourceStorageBytes();
#if LBM_ENABLE_TEST_HOOKS
    stats->even_target_slots = state.even_writer->TargetSlots();
    stats->odd_target_slots = state.odd_writer->TargetSlots();
    stats->even_target_boxes = state.even_writer->TargetBoxes();
    stats->odd_target_boxes = state.odd_writer->TargetBoxes();
#endif
  }
  auto const& masses = [&]() -> auto const& {
    profile::HostTimer const timer(&profile::Metrics::reflect_s);
    using Output = ReflectedPopulationGpu::SourceOutput;
    return state.gpu->ComputeDevice(
        samples, state.collect_loads ? Output::Loads : Output::RoutesOnly);
  }();
  if (state.collect_loads) {
    state.AccumulateLoad();
  }
  state.prepared_even = old_step_even;
  auto& routes = old_step_even ? *state.even_routes : *state.odd_routes;
  auto& writer = old_step_even ? *state.even_writer : *state.odd_writer;
  {
    profile::HostTimer const timer(&profile::Metrics::route_s);
    state.prepared_masses = routes.RouteDevice(masses);
  }
  {
    profile::HostTimer const timer(&profile::Metrics::writer_s);
    writer.PrepareImplicit(samples);
  }

  state.prepared = true;
} catch (std::exception const& error) {
  AbortParallelReflection(old_step_even, error.what());
  throw;
} catch (...) {
  AbortParallelReflection(old_step_even, "unknown exception");
  throw;
}

void ReflectedTransportCorrection::Apply(DistributionFab& next_state,
                                         bool old_step_even) {
  BL_PROFILE("LBM.ReflectedTransportCorrection::Apply");
  auto& state = *m_impl;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      state.prepared && state.prepared_even == old_step_even,
      "Reflected transport correction AA parity differs.");
  {
    profile::HostTimer const timer(&profile::Metrics::apply_s);
    (old_step_even ? state.even_writer : state.odd_writer)
        ->Apply(next_state, state.prepared_masses);
    state.prepared_masses = {};
  }

  state.prepared = false;
}

std::array<double, 3> ReflectedTransportCorrection::MomentCenter() const {
  return m_impl->moment_center;
}

std::array<double, 3>
ReflectedTransportCorrection::AccumulatedLocalBodyImpulse() const {
  return m_impl->accumulated_body_impulse;
}

std::array<double, 3>
ReflectedTransportCorrection::AccumulatedLocalBodyTorqueImpulse() const {
  return m_impl->accumulated_body_torque_impulse;
}

void ReflectedTransportCorrection::SetCollectLoads(bool collect_loads) {
  m_impl->collect_loads = collect_loads;
}

void ReflectedTransportCorrection::PlanBodyLoads(
    std::vector<BodyRegion> const& bodies) {
  AMREX_ALWAYS_ASSERT(m_impl->gpu);
  m_impl->gpu->PlanBodyLoads(bodies);
  m_impl->body_loads.assign(6 * bodies.size(), 0.);
}
std::vector<double> const&
ReflectedTransportCorrection::LocalBodyLoads() const {
  return m_impl->body_loads;
}
void ReflectedTransportCorrection::ResetAccumulatedLoad() {
  std::fill(m_impl->body_loads.begin(), m_impl->body_loads.end(), 0.);
  m_impl->accumulated_body_impulse = {};
  m_impl->accumulated_body_torque_impulse = {};
}

} // namespace lbm3d::ibm
