#include <AMReX_BLProfiler.H>
#include "ReflectedTransportCorrection.H"
#include <MpiProfile.H>

#include "ReflectedPopulationGather.H"
#include "CurvedWallSampler.H"
#include "WallFeedback.H"
#include "ReflectedPopulationGpu.H"
#include "ReflectedTargetRoutes.H"
#include "ReflectedTargetRows.H"
#include "ReflectedTargetWriter.H"

#include <D3Q19.H>
#include <PopulationReserve.H>
#include <PhysicalPopulations.H>
#include <SurfelData.H>

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParallelDescriptor.H>

#include <array>
#include <cmath>
#include <limits>
#include <initializer_list>
#include <iterator>
#include <map>
#include <memory>

#include <utility>
#include <vector>

namespace lbm3d::ibm {
namespace {

using CellIndex = case_io::CellIndex;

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
        double const lower =
            geometry.ProbLo(axis) +
            (boundary.cell[axis] - geometry.Domain().smallEnd(axis)) *
                geometry.CellSize(axis);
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
  Impl(std::vector<case_io::EbBlock> transport_boxes,
       std::vector<SurfelBoxData> const& surfel_boxes,
       amrex::BoxArray const& boxes, amrex::DistributionMapping const& mapping,
       amrex::Geometry const& geometry, bool record_loads,
       int feedback_subdivisions)
      : geometry(geometry), collect_loads(record_loads),
        moment_center(ComputeEbSurfaceCenter(transport_boxes, geometry)) {
    // A package has one transport schema, independent of partitioning.
    // Empty ranks contribute no mode and still enter the collective.
    int modes[3] = {};
    for (auto const& box : transport_boxes)
      modes[box.wall_sampling ? 2 : box.wall_guard ? 1 : 0] = 1;
    amrex::ParallelDescriptor::ReduceIntMax(modes, 3);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        modes[0] + modes[1] + modes[2] == 1,
        "Mixed wall sampling schemas across EB2 blocks or missing EB2 records");
    sampling = modes[2] != 0;
    wall_guard = sampling || modes[1];
    if (feedback_subdivisions) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          sampling && feedback_subdivisions > 0,
          "wall.model=eb_spalding requires a new EB2 package with "
          "surface.eb_wall_guard=1 and surface.eb_wall_sampling=1.");
      wall_guard = true;
      feedback = std::make_unique<WallFeedback>(
          transport_boxes, feedback_subdivisions, boxes, mapping, geometry,
          surfel_boxes, moment_center);
    }
    for (auto& box : transport_boxes) {
      stencils.insert(stencils.end(),
                      std::make_move_iterator(box.stencils.begin()),
                      std::make_move_iterator(box.stencils.end()));
      AMREX_ALWAYS_ASSERT(box.wall_guard == wall_guard);
      for (auto const& cell : box.sources) {
        AppendEbSources(cell, geometry, sources);
        for (auto const& row : cell.guards) {
          auto& bounds = departure_bounds[{cell.source, row.q}];
          for (int d = 0; d < 3; ++d) {
            bounds.low[d] = row.low[d];
            bounds.high[d] = row.high[d];
          }
          bounds.floor =
              PopulationReserve(double(d3q19::weight_numerators[row.q]) /
                                d3q19::weight_denominator);
        }
      }
      gradients.insert(gradients.end(),
                       std::make_move_iterator(box.gradients.begin()),
                       std::make_move_iterator(box.gradients.end()));
    }
    std::vector<case_io::EbBlock>().swap(transport_boxes);
    even_routes = std::make_unique<ReflectedTargetRoutes>(
        sources, boxes, mapping, geometry, true);
    odd_routes = std::make_unique<ReflectedTargetRoutes>(
        sources, boxes, mapping, geometry, false);
    std::vector<CellIndex> const empty;
    auto const& receivers = feedback ? feedback->Receivers() : empty;
    even_rows = std::make_unique<ReflectedTargetRows>(
        sources, surfel_boxes, *even_routes, boxes, mapping, geometry, true,
        receivers);
    odd_rows = std::make_unique<ReflectedTargetRows>(
        sources, surfel_boxes, *odd_routes, boxes, mapping, geometry, false,
        receivers);
    std::map<CellIndex, int> source_masks;
    for (auto const& source : sources) {
      source_masks[source.source_cell] |= 1 << source.incoming_direction;
      needed_values.push_back({source.source_cell, source.incoming_direction});
    }
    for (auto const& gradient : gradients) {
      int const source_directions = source_masks.at(gradient.source_cell);
      for (auto const& neighbor : gradient.neighbors) {
        for (int q = 0; q < d3q19::ndir; ++q) {
          if (source_directions & (1 << q)) {
            needed_values.push_back({neighbor.cell, q});
          }
        }
      }
    }
    for (auto const* rows : {even_rows.get(), odd_rows.get()}) {
      if (feedback && rows == even_rows.get())
        continue;
      for (auto const& row : rows->Rows()) {
        if (row.has_implicit_predecessor) {
          needed_values.push_back(
              {row.implicit_predecessor_cell, row.outgoing_direction});
        }
      }
    }
  }

  void Initialize(DistributionFab const& distribution) {
    if (sampling) {
      sampler = std::make_unique<CurvedWallSampler>(stencils, distribution);
      std::vector<case_io::WallStencil>().swap(stencils);
    }
    gather = std::make_unique<ReflectedPopulationGather>(
        distribution, std::move(needed_values));
    gpu = std::make_unique<ReflectedPopulationGpu>(
        std::move(sources), std::move(gradients), gather->Cells(),
        departure_bounds);
    departure_bounds.clear();
    CheckRouteOrder(*gpu, *even_routes);
    CheckRouteOrder(*gpu, *odd_routes);
    gpu->ReleaseRouteMetadata();
    std::vector<ReflectedTargetWriter::Key> even_keys, odd_keys;
    even_writer = std::make_unique<ReflectedTargetWriter>(
        *even_rows, gather->Cells(), distribution,
        even_routes->TargetRoutes().size(), wall_guard,
        feedback ? &even_keys : nullptr, !feedback);
    even_rows.reset();
    odd_writer = std::make_unique<ReflectedTargetWriter>(
        *odd_rows, gather->Cells(), distribution,
        odd_routes->TargetRoutes().size(), wall_guard,
        feedback ? &odd_keys : nullptr);
    if (feedback)
      feedback->Bind(odd_keys, even_keys, distribution, *gpu);
    odd_rows.reset();
    // Feedback routes from the physical owner on both parities. The even
    // route plan is needed only to construct and verify its AA addresses.
    if (feedback)
      even_routes.reset();
    else
      even_routes->ReleaseRouteRecords();
    odd_routes->ReleaseRouteRecords();
  }

  std::vector<double> body_loads;
  void AccumulateLoad() {
    gpu->AccumulateBodyLoads(geometry, moment_center, body_loads);
    ReflectedBodyLoad const load = gpu->ReduceBodyLoad(geometry, moment_center);
    for (int axis = 0; axis < 3; ++axis) {
      accumulated_body_impulse[axis] += load.impulse[axis];
      accumulated_body_torque_impulse[axis] += load.torque_impulse[axis];
    }
  }

  amrex::Geometry geometry;
  bool collect_loads;
  bool wall_guard = false;
  bool sampling = false;
  std::unique_ptr<WallFeedback> feedback;
  std::vector<case_io::WallStencil> stencils;
  std::unique_ptr<CurvedWallSampler> sampler;
  ReflectedPopulationGpu::BoundsMap departure_bounds;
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
    std::vector<case_io::EbBlock> local_transport_boxes,
    std::vector<SurfelBoxData> const& local_surfel_boxes,
    amrex::BoxArray const& boxes, amrex::DistributionMapping const& mapping,
    amrex::Geometry const& geometry, bool collect_loads,
    int feedback_subdivisions)
    : m_impl(std::make_unique<Impl>(
          std::move(local_transport_boxes), local_surfel_boxes, boxes, mapping,
          geometry, collect_loads, feedback_subdivisions)) {}

ReflectedTransportCorrection::~ReflectedTransportCorrection() = default;

void ReflectedTransportCorrection::Initialize(
    DistributionFab const& distribution) {
  BL_PROFILE("LBM.ReflectedTransportCorrection::Initialize");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !m_impl->gather, "Reflected transport was already initialized.");
  m_impl->Initialize(distribution);
}

bool ReflectedTransportCorrection::AllowsOddCollisionSplit() const {
  // The fixed writer consumes prepared masses only after reverse scatter.
  // Keep the separate wall feedback path on its validated batched schedule.
  return !m_impl->feedback;
}

void ReflectedTransportCorrection::Prepare(
    DistributionFab const& old_state, PhysicalPopulationReader const& physical,
    amrex::Real tau, bool old_step_even) {
  BL_PROFILE("LBM.ReflectedTransportCorrection::Prepare");
  auto& state = *m_impl;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !state.prepared, "Reflected transport correction was prepared twice.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      state.gather, "Initialize reflected transport before its first step.");
  if (state.sampler)
    state.sampler->Prepare(old_state, physical, tau);
  auto const& samples = [&]() -> auto const& {
    profile::HostTimer const timer(&profile::Metrics::gather_s);
    return state.gather->Gather(physical, tau);
  }();
  if (auto* stats = profile::current) {
    stats->sources += state.gpu->Sources().size();
#if LBM_ENABLE_TEST_HOOKS
    stats->even_target_slots = state.even_writer->TargetSlots();
    stats->odd_target_slots = state.odd_writer->TargetSlots();
    stats->even_target_boxes = state.even_writer->TargetBoxes();
    stats->odd_target_boxes = state.odd_writer->TargetBoxes();
#endif
  }
  auto const& masses = [&]() -> auto const& {
    profile::HostTimer const timer(&profile::Metrics::reflect_s);
    return state.gpu->ComputeDevice(samples);
  }();
  // Validate the old-state sample before any target is read or any load
  // accumulated. A failed solve leaves its target slot undefined.
  if (state.sampler)
    state.sampler->Check();
  if (state.collect_loads) {
    state.AccumulateLoad();
  }
  state.prepared_even = old_step_even;
  bool const use_even = state.prepared_even && !state.feedback;
  auto& routes = use_even ? *state.even_routes : *state.odd_routes;
  auto& writer = use_even ? *state.even_writer : *state.odd_writer;
  {
    profile::HostTimer const timer(&profile::Metrics::route_s);
    routes.RouteDevice(masses, writer.RouteMassBuffer());
  }
  {
    profile::HostTimer const timer(&profile::Metrics::writer_s);
    writer.PrepareImplicit(samples);
    if (state.feedback)
      state.feedback->Prepare({*state.gpu, state.sampler->Targets()}, writer,
                              old_step_even, state.collect_loads,
                              state.accumulated_body_impulse,
                              state.accumulated_body_torque_impulse);
  }

  state.prepared = true;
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
        ->Apply(next_state, state.feedback
                                ? &state.feedback->Masses(old_step_even)
                                : nullptr);
  }

#if LBM_ENABLE_TEST_HOOKS
  if (state.feedback)
    state.feedback->RecordAppliedStep(old_step_even);
#endif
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

#if LBM_ENABLE_TEST_HOOKS
void ReflectedTransportCorrection::BeginWallWindow(int fine_step) {
  AMREX_ALWAYS_ASSERT(m_impl->feedback && !m_impl->prepared);
  m_impl->feedback->BeginWindow(fine_step);
}
std::array<WallLimitTotals, 2> ReflectedTransportCorrection::TakeWallWindow() {
  AMREX_ALWAYS_ASSERT(m_impl->feedback && !m_impl->prepared);
  return m_impl->feedback->TakeWindow();
}
WallStepView WallStepView::Enable(ReflectedTransportCorrection& correction) {
  auto& state = *correction.m_impl;
  AMREX_ALWAYS_ASSERT(state.gpu && state.sampler && !state.prepared);
  state.gpu->EnableWallTrace();
  return {*state.gpu, state.sampler->Targets(), state.feedback.get(),
          state.sampler.get()};
}
#endif
bool ReflectedTransportCorrection::HasWallSampling() const {
  return m_impl->sampling;
}
std::array<double, 4> ReflectedTransportCorrection::LocalWallTarget() const {
  return m_impl->sampler->LocalSummary();
}
std::array<double, 4> ReflectedTransportCorrection::LocalWallLimits() const {
  return m_impl->feedback ? m_impl->feedback->LocalLimitSummary()
                          : std::array<double, 4>{};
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
