#include "ReflectedTransportCorrection.H"

#include "ReflectedPopulationGather.H"
#include "ReflectedPopulationGpu.H"
#include "ReflectedTargetRoutes.H"
#include "ReflectedTargetRows.H"
#include "ReflectedTargetWriter.H"
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <memory>
#include <set>
#include <utility>
#include <vector>

namespace lbm3d::ibm {
namespace {

using CellIndex = case_io::CellIndex;

std::array<double, 3>
SurfaceCenter(std::vector<SurfelBoxData> const& local_boxes) {
  std::set<std::pair<std::uint64_t, CellIndex>> seen;
  double area = 0.0;
  std::array<double, 3> first_moment{};
  for (auto const& box : local_boxes) {
    for (auto const& direction : box.directions) {
      if (!seen.emplace(direction.triangle_id, direction.surfel_cell).second) {
        continue;
      }
      area += direction.area;
      for (int axis = 0; axis < 3; ++axis) {
        first_moment[axis] += direction.area * direction.centroid[axis];
      }
    }
  }
  amrex::ParallelDescriptor::ReduceRealSum(area);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(area > 0.0,
                                   "V13 Surfel surface has no positive area.");
  for (double& component : first_moment) {
    amrex::ParallelDescriptor::ReduceRealSum(component);
    component /= area;
  }
  return first_moment;
}

void CheckRouteOrder(ReflectedPopulationGpu const& gpu,
                     ReflectedTargetRoutes const& routes) {
  auto const& gpu_routes = gpu.Routes();
  auto const& source_routes = routes.SourceRoutes();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      gpu_routes.size() == source_routes.size(),
      "V13 source and AA target route counts differ.");
  for (std::size_t index = 0; index < gpu_routes.size(); ++index) {
    auto const& gpu_route = gpu_routes[index];
    auto const& target_route = source_routes[index];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        gpu_route.source_cell == target_route.source_cell &&
            gpu_route.incoming_direction == target_route.incoming_direction &&
            gpu_route.target_cell == target_route.target_cell &&
            gpu_route.outgoing_direction == target_route.outgoing_direction,
        "V13 source and AA target route order differs.");
  }
}

} // namespace

struct ReflectedTransportCorrection::Impl {
  Impl(std::vector<case_io::ReflectedTransportBoxData> transport_boxes,
       std::vector<SurfelBoxData> surfel_boxes, amrex::BoxArray const& boxes,
       amrex::DistributionMapping const& mapping,
       amrex::Geometry const& geometry, bool record_loads)
      : geometry(geometry), collect_loads(record_loads),
        moment_center(SurfaceCenter(surfel_boxes)) {
    for (auto& box : transport_boxes) {
      sources.insert(sources.end(),
                     std::make_move_iterator(box.sources.begin()),
                     std::make_move_iterator(box.sources.end()));
      gradients.insert(gradients.end(),
                       std::make_move_iterator(box.gradients.begin()),
                       std::make_move_iterator(box.gradients.end()));
    }
    even_routes = std::make_unique<ReflectedTargetRoutes>(
        sources, boxes, mapping, geometry, true);
    odd_routes = std::make_unique<ReflectedTargetRoutes>(
        sources, boxes, mapping, geometry, false);
    even_rows = std::make_unique<ReflectedTargetRows>(
        sources, surfel_boxes, *even_routes, boxes, mapping, geometry, true);
    odd_rows = std::make_unique<ReflectedTargetRows>(
        sources, surfel_boxes, *odd_routes, boxes, mapping, geometry, false);
    for (auto const& source : sources) {
      needed_cells.push_back(source.source_cell);
    }
    for (auto const& gradient : gradients) {
      for (auto const& neighbor : gradient.neighbors) {
        needed_cells.push_back(neighbor.cell);
      }
    }
    auto const& even_implicit = even_rows->ImplicitCells();
    needed_cells.insert(needed_cells.end(), even_implicit.begin(),
                        even_implicit.end());
    auto const& odd_implicit = odd_rows->ImplicitCells();
    needed_cells.insert(needed_cells.end(), odd_implicit.begin(),
                        odd_implicit.end());
  }

  void Initialize(DistributionFab const& distribution) {
    gather =
        std::make_unique<ReflectedPopulationGather>(distribution, needed_cells);
    gpu = std::make_unique<ReflectedPopulationGpu>(sources, gradients,
                                                   gather->Cells());
    CheckRouteOrder(*gpu, *even_routes);
    CheckRouteOrder(*gpu, *odd_routes);
    even_writer = std::make_unique<ReflectedTargetWriter>(
        *even_rows, gather->Cells(), distribution,
        even_routes->TargetRoutes().size());
    odd_writer = std::make_unique<ReflectedTargetWriter>(
        *odd_rows, gather->Cells(), distribution,
        odd_routes->TargetRoutes().size());
  }

  void AccumulateLoad() {
    ReflectedBodyLoad const load = gpu->ReduceBodyLoad(geometry, moment_center);
    for (int axis = 0; axis < 3; ++axis) {
      accumulated_body_impulse[axis] += load.impulse[axis];
      accumulated_body_torque_impulse[axis] += load.torque_impulse[axis];
    }
  }

  amrex::Geometry geometry;
  bool collect_loads;
  std::array<double, 3> moment_center{};
  std::vector<case_io::TransportSourceData> sources;
  std::vector<case_io::GradientStencilData> gradients;
  std::vector<CellIndex> needed_cells;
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
  bool next_even = true;
  bool prepared_even = false;
  bool prepared = false;
};

ReflectedTransportCorrection::ReflectedTransportCorrection(
    std::vector<case_io::ReflectedTransportBoxData> local_transport_boxes,
    std::vector<SurfelBoxData> local_surfel_boxes, amrex::BoxArray const& boxes,
    amrex::DistributionMapping const& mapping, amrex::Geometry const& geometry,
    bool collect_loads)
    : m_impl(std::make_unique<Impl>(std::move(local_transport_boxes),
                                    std::move(local_surfel_boxes), boxes,
                                    mapping, geometry, collect_loads)) {}

ReflectedTransportCorrection::~ReflectedTransportCorrection() = default;

void ReflectedTransportCorrection::Prepare(
    DistributionFab const& old_state, PhysicalPopulationReader const& physical,
    amrex::Real tau) {
  auto& state = *m_impl;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!state.prepared,
                                   "V13 correction was prepared twice.");
  if (!state.gather) {
    state.Initialize(old_state);
  }
  auto const& samples = state.gather->Gather(physical, tau);
  auto result = state.gpu->Compute(samples, false);
  if (state.collect_loads) {
    state.AccumulateLoad();
  }
  state.prepared_even = state.next_even;
  auto& routes = state.prepared_even ? *state.even_routes : *state.odd_routes;
  auto& writer = state.prepared_even ? *state.even_writer : *state.odd_writer;
  auto const& target_masses = routes.Route(result.route_masses);
  writer.Prepare(target_masses, samples);
  state.prepared = true;
}

void ReflectedTransportCorrection::Apply(DistributionFab& next_state,
                                         bool old_step_even) {
  auto& state = *m_impl;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(state.prepared &&
                                       state.prepared_even == old_step_even,
                                   "V13 correction AA parity differs.");
  (old_step_even ? state.even_writer : state.odd_writer)->Apply(next_state);
  state.prepared = false;
  state.next_even = !old_step_even;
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

void ReflectedTransportCorrection::ResetAccumulatedLoad() {
  m_impl->accumulated_body_impulse = {};
  m_impl->accumulated_body_torque_impulse = {};
}

} // namespace lbm3d::ibm
