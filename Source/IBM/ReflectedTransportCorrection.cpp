#include "ReflectedTransportCorrection.H"

#include "ReflectedPopulationGather.H"
#include "ReflectedPopulationGpu.H"
#include "ReflectedTargetRoutes.H"
#include "ReflectedTargetRows.H"
#include "ReflectedTargetWriter.H"
#include "SurfelSurfaceCenter.H"

#include <D3Q19.H>
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>

#include <array>
#include <initializer_list>
#include <iterator>
#include <map>
#include <memory>
#include <utility>
#include <vector>

namespace lbm3d::ibm {
namespace {

using CellIndex = case_io::CellIndex;

void CheckRouteOrder(ReflectedPopulationGpu const& gpu,
                     ReflectedTargetRoutes const& routes) {
  auto const& gpu_routes = gpu.Routes();
  auto const& source_routes = routes.SourceRoutes();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      gpu_routes.size() == source_routes.size(),
      "Reflected transport source and AA target route counts differ.");
  for (std::size_t index = 0; index < gpu_routes.size(); ++index) {
    auto const& gpu_route = gpu_routes[index];
    auto const& target_route = source_routes[index];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        gpu_route.source_cell == target_route.source_cell &&
            gpu_route.incoming_direction == target_route.incoming_direction &&
            gpu_route.target_cell == target_route.target_cell &&
            gpu_route.outgoing_direction == target_route.outgoing_direction,
        "Reflected transport source and AA target route order differs.");
  }
}

} // namespace

struct ReflectedTransportCorrection::Impl {
  Impl(std::vector<case_io::ReflectedTransportBoxData> transport_boxes,
       std::vector<SurfelBoxData> const& surfel_boxes,
       amrex::BoxArray const& boxes, amrex::DistributionMapping const& mapping,
       amrex::Geometry const& geometry, bool record_loads)
      : geometry(geometry), collect_loads(record_loads),
        moment_center(ComputeSurfelSurfaceCenter(surfel_boxes)) {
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
    std::map<CellIndex, int> source_masks;
    for (auto const& source : sources) {
      source_masks[source.source_cell] |= 1 << source.incoming_direction;
      needed_values.push_back({source.source_cell, source.incoming_direction});
    }
    for (auto const& gradient : gradients) {
      auto const source = source_masks.find(gradient.source_cell);
      if (source == source_masks.end()) {
        continue;
      }
      for (auto const& neighbor : gradient.neighbors) {
        for (int q = 0; q < d3q19::ndir; ++q) {
          if (source->second & (1 << q)) {
            needed_values.push_back({neighbor.cell, q});
          }
        }
      }
    }
    for (auto const* rows : {even_rows.get(), odd_rows.get()}) {
      for (auto const& row : rows->Rows()) {
        if (row.has_implicit_predecessor) {
          needed_values.push_back(
              {row.implicit_predecessor_cell, row.outgoing_direction});
        }
      }
    }
  }

  void Initialize(DistributionFab const& distribution) {
    gather = std::make_unique<ReflectedPopulationGather>(
        distribution, std::move(needed_values));
    gpu = std::make_unique<ReflectedPopulationGpu>(
        std::move(sources), std::move(gradients), gather->Cells());
    CheckRouteOrder(*gpu, *even_routes);
    CheckRouteOrder(*gpu, *odd_routes);
    even_writer = std::make_unique<ReflectedTargetWriter>(
        *even_rows, gather->Cells(), distribution,
        even_routes->TargetRoutes().size());
    odd_writer = std::make_unique<ReflectedTargetWriter>(
        *odd_rows, gather->Cells(), distribution,
        odd_routes->TargetRoutes().size());
    // The writers own their GPU slot jobs; row plans are no longer read.
    even_rows.reset();
    odd_rows.reset();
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
  std::vector<ReflectedPopulationGather::DirectionRequest> needed_values;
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
  bool prepared_even = false;
  bool prepared = false;
};

ReflectedTransportCorrection::ReflectedTransportCorrection(
    std::vector<case_io::ReflectedTransportBoxData> local_transport_boxes,
    std::vector<SurfelBoxData> const& local_surfel_boxes,
    amrex::BoxArray const& boxes, amrex::DistributionMapping const& mapping,
    amrex::Geometry const& geometry, bool collect_loads)
    : m_impl(std::make_unique<Impl>(std::move(local_transport_boxes),
                                    local_surfel_boxes, boxes, mapping,
                                    geometry, collect_loads)) {}

ReflectedTransportCorrection::~ReflectedTransportCorrection() = default;

void ReflectedTransportCorrection::Prepare(
    DistributionFab const& old_state, PhysicalPopulationReader const& physical,
    amrex::Real tau, bool old_step_even) {
  auto& state = *m_impl;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !state.prepared, "Reflected transport correction was prepared twice.");
  if (!state.gather) {
    state.Initialize(old_state);
  }
  auto const& samples = state.gather->Gather(physical, tau);
  auto const& result = state.gpu->Compute(samples, false);
  if (state.collect_loads) {
    state.AccumulateLoad();
  }
  state.prepared_even = old_step_even;
  auto& routes = state.prepared_even ? *state.even_routes : *state.odd_routes;
  auto& writer = state.prepared_even ? *state.even_writer : *state.odd_writer;
  auto const& target_masses =
      routes.Route(result.route_masses.data(), result.route_masses.size());
  writer.Prepare(target_masses, samples);
  state.prepared = true;
}

void ReflectedTransportCorrection::Apply(DistributionFab& next_state,
                                         bool old_step_even) {
  auto& state = *m_impl;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      state.prepared && state.prepared_even == old_step_even,
      "Reflected transport correction AA parity differs.");
  (old_step_even ? state.even_writer : state.odd_writer)->Apply(next_state);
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

void ReflectedTransportCorrection::ResetAccumulatedLoad() {
  m_impl->accumulated_body_impulse = {};
  m_impl->accumulated_body_torque_impulse = {};
}

} // namespace lbm3d::ibm
