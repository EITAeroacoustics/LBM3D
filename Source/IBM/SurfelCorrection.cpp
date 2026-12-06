#include "SurfelCorrection.H"

#include "SurfelBounce.H"
#include "SurfelBounceRoutes.H"
#include "SurfelDirectPlan.H"
#include "SurfelGather.H"
#include "SurfelGpuBounce.H"
#include "SurfelGpuSampler.H"
#include "SurfelGpuSlotWriter.H"
#include "SurfelGrid.H"
#include "SurfelSlotRoutes.H"
#include "SurfelSlotValues.H"
#include "SurfelSweptExchange.H"
#include "SurfelVolumeExchange.H"

#include <D3Q19.H>
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <array>
#include <cstdint>
#include <memory>
#include <set>
#include <utility>
#include <vector>

namespace lbm3d::ibm {
namespace {

void CheckEvenSlotGuard(std::vector<SurfelBoxData> const& local_boxes,
                        amrex::BoxArray const& boxes,
                        amrex::Geometry const& geometry) {
  std::set<std::array<int, 3>> required;
  auto const& domain = geometry.Domain();
  for (auto const& box : local_boxes) {
    for (auto const& direction : box.directions) {
      for (auto const& support : direction.supports) {
        std::array<int, 3> even_slot{};
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            detail::ShiftCell(support.source_cell, direction.incoming_direction,
                              1, geometry, even_slot),
            "Even-step Surfel slot leaves the physical domain.");
        for (int oz = -2; oz <= 2; ++oz) {
          for (int oy = -2; oy <= 2; ++oy) {
            for (int ox = -2; ox <= 2; ++ox) {
              std::array<int, 3> cell{even_slot[0] + ox, even_slot[1] + oy,
                                      even_slot[2] + oz};
              for (int axis = 0; axis < 3; ++axis) {
                if (cell[axis] < domain.smallEnd(axis)) {
                  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                      geometry.isPeriodic(axis),
                      "Surfel even-slot guard leaves a nonperiodic domain.");
                  cell[axis] += domain.length(axis);
                } else if (cell[axis] > domain.bigEnd(axis)) {
                  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                      geometry.isPeriodic(axis),
                      "Surfel even-slot guard leaves a nonperiodic domain.");
                  cell[axis] -= domain.length(axis);
                }
              }
              required.insert(cell);
            }
          }
        }
      }
    }
  }
  for (auto const& cell : required) {
    amrex::IntVect const index(AMREX_D_DECL(cell[0], cell[1], cell[2]));
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        boxes.intersections(amrex::Box(index, index)).size() == 1,
        "Even-step Surfel slot guard must lie in a finest valid grid.");
  }
}

} // namespace

struct SurfelCorrection::Impl {
  explicit Impl(std::vector<SurfelBoxData> local, amrex::BoxArray const& boxes,
                amrex::DistributionMapping const& mapping,
                amrex::Geometry const& geometry, bool collect_loads)
      : local_boxes(std::move(local)), geometry(geometry),
        gather_plan(BuildSurfelGatherPlan(local_boxes, boxes, mapping)),
        collect_loads(collect_loads) {
    CheckEvenSlotGuard(local_boxes, boxes, geometry);
    auto const nearby =
        ExchangeSurfelCellVolumes(local_boxes, boxes, mapping, geometry);
    auto const swept = ExchangeSurfelSweptVolumes(local_boxes, gather_plan);
    direct = BuildSurfelDirectPlan(nearby, swept, boxes, mapping, geometry);
    odd_direct = BuildOddDirectRoutePlan(direct, boxes, mapping, geometry);
    even_bounce = BuildSurfelBounceRoutePlan(local_boxes, boxes, mapping,
                                             geometry, false);
    odd_bounce =
        BuildSurfelBounceRoutePlan(local_boxes, boxes, mapping, geometry, true);
    auto const even_slots = BuildSurfelSlotPlan(
        direct, BounceSlotAddresses(even_bounce, geometry), false);
    auto const odd_slots = BuildSurfelSlotPlan(
        odd_direct.records, BounceSlotAddresses(odd_bounce, geometry), true);
    even_writer =
        std::make_unique<SurfelGpuSlotWriter>(even_slots, boxes, mapping);
    odd_writer =
        std::make_unique<SurfelGpuSlotWriter>(odd_slots, boxes, mapping);
    for (int index = 0; index < direct.size(); ++index) {
      if (direct[index].direct_volume > 0.0) {
        direct_sample_indices.push_back(index);
        direct_requests.push_back(
            {direct[index].source_cell, direct[index].direction});
      }
    }
    std::set<std::pair<std::uint64_t, std::array<int, 3>>> seen_surfels;
    double surface_area = 0.0;
    for (auto const& box : local_boxes) {
      for (auto const& direction : box.directions) {
        if (seen_surfels.insert({direction.triangle_id, direction.surfel_cell})
                .second) {
          surface_area += direction.area;
          for (int axis = 0; axis < 3; ++axis) {
            moment_center[axis] += direction.area * direction.centroid[axis];
          }
        }
      }
    }
    amrex::ParallelDescriptor::ReduceRealSum(surface_area);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(surface_area > 0.0,
                                     "Surfel surface area must be positive.");
    for (double& component : moment_center) {
      amrex::ParallelDescriptor::ReduceRealSum(component);
      component /= surface_area;
    }
    double cell_volume = 1.0;
    for (int axis = 0; axis < 3; ++axis) {
      cell_volume *= geometry.CellSize(axis);
    }
    double local_missing = 0.0;
    for (auto const& box : local_boxes) {
      for (auto const& cell : box.fluid_cells) {
        special_requests.push_back({cell.cell, 0});
        double const missing = cell_volume - cell.volume;
        missing_volumes.push_back(missing);
        local_missing += missing;
      }
    }
    amrex::ParallelDescriptor::ReduceRealSum(local_missing);
    missing_fluid_volume = local_missing;
    fluid_volume = boxes.numPts() * cell_volume - missing_fluid_volume;
    gpu_bounce = std::make_unique<SurfelGpuBounce>(local_boxes, moment_center,
                                                   collect_loads);
  }

  std::vector<SurfelBoxData> local_boxes;
  amrex::Geometry geometry;
  SurfelGatherPlan gather_plan;
  bool collect_loads;
  std::vector<DirectTransportRecord> direct;
  OddDirectRoutePlan odd_direct;
  SurfelBounceRoutePlan even_bounce;
  SurfelBounceRoutePlan odd_bounce;
  std::unique_ptr<SurfelGpuSlotWriter> even_writer;
  std::unique_ptr<SurfelGpuSlotWriter> odd_writer;
  std::vector<SurfelRequest> direct_requests;
  std::vector<int> direct_sample_indices;
  std::array<double, 3> moment_center{};
  std::unique_ptr<SurfelGpuSampler> support_sampler;
  std::unique_ptr<SurfelGpuBounce> gpu_bounce;
  std::unique_ptr<SurfelGpuSampler> direct_sampler;
  std::unique_ptr<SurfelGpuSampler> special_sampler;
  std::vector<SurfelRequest> special_requests;
  std::vector<double> missing_volumes;
  double fluid_volume = 0.0;
  double missing_fluid_volume = 0.0;
  std::array<double, 3> body_impulse{};
  std::array<double, 3> body_torque_impulse{};
  std::array<double, 3> accumulated_body_impulse{};
  std::array<double, 3> accumulated_body_torque_impulse{};
  bool next_even = true;
  bool prepared_even = false;
  bool prepared = false;
};

SurfelCorrection::SurfelCorrection(std::vector<SurfelBoxData> local_boxes,
                                   amrex::BoxArray const& boxes,
                                   amrex::DistributionMapping const& mapping,
                                   amrex::Geometry const& geometry,
                                   bool collect_loads)
    : m_impl(std::make_unique<Impl>(std::move(local_boxes), boxes, mapping,
                                    geometry, collect_loads)) {}

SurfelCorrection::~SurfelCorrection() = default;

void SurfelCorrection::Prepare(DistributionFab const& old_state,
                               PhysicalPopulationReader const& physical,
                               amrex::Real tau) {
  auto& state = *m_impl;
  AMREX_ALWAYS_ASSERT(!state.prepared);
  if (!state.support_sampler) {
    state.support_sampler = std::make_unique<SurfelGpuSampler>(
        old_state, state.gather_plan.sample_requests);
    state.direct_sampler =
        std::make_unique<SurfelGpuSampler>(old_state, state.direct_requests);
  }
  auto const support_samples = GatherSurfelSamples(
      state.gather_plan, [&](std::vector<SurfelRequest> const&,
                             std::vector<SurfelSample>& samples) {
        state.support_sampler->Sample(physical, tau, samples);
      });
  auto const bounce = state.gpu_bounce->Compute(support_samples);
  if (state.collect_loads) {
    state.body_impulse = bounce.body_impulse;
    state.body_torque_impulse = bounce.body_torque_impulse;
    for (int axis = 0; axis < 3; ++axis) {
      state.accumulated_body_impulse[axis] += bounce.body_impulse[axis];
      state.accumulated_body_torque_impulse[axis] +=
          bounce.body_torque_impulse[axis];
    }
  }
  std::vector<SurfelSample> direct_samples(state.direct_requests.size());
  state.direct_sampler->Sample(physical, tau, direct_samples);
  std::vector<double> source_post_collision(state.direct.size());
  for (int request = 0; request < direct_samples.size(); ++request) {
    source_post_collision[state.direct_sample_indices[request]] =
        direct_samples[request].post_collision_population;
  }
  state.prepared_even = state.next_even;
  if (state.prepared_even) {
    auto routed = RouteSurfelBounceMass(state.even_bounce, bounce.contributions,
                                        state.geometry);
    state.even_writer->Prepare(source_post_collision, routed);
  } else {
    auto routed = RouteSurfelBounceMass(state.odd_bounce, bounce.contributions,
                                        state.geometry);
    auto odd_post =
        RouteOddDirectPostCollision(state.odd_direct, source_post_collision);
    state.odd_writer->Prepare(odd_post, routed);
  }
  state.prepared = true;
}

void SurfelCorrection::Apply(DistributionFab& next_state, bool old_step_even) {
  auto& state = *m_impl;
  AMREX_ALWAYS_ASSERT(state.prepared);
  AMREX_ALWAYS_ASSERT(state.prepared_even == old_step_even);
  (old_step_even ? state.even_writer : state.odd_writer)->Apply(next_state);
  state.prepared = false;
  state.next_even = !old_step_even;
}

double
SurfelCorrection::MissingFluidMass(DistributionFab const& distribution,
                                   PhysicalPopulationReader const& physical,
                                   amrex::Real tau) {
  auto& state = *m_impl;
  if (!state.special_sampler) {
    state.special_sampler = std::make_unique<SurfelGpuSampler>(
        distribution, state.special_requests);
  }
  std::vector<SurfelSample> samples(state.special_requests.size());
  state.special_sampler->Sample(physical, tau, samples);
  double missing_mass = 0.0;
  for (int index = 0; index < samples.size(); ++index) {
    missing_mass += state.missing_volumes[index] * samples[index].rho;
  }
  amrex::ParallelDescriptor::ReduceRealSum(missing_mass);
  return missing_mass;
}

double SurfelCorrection::FluidVolume() const { return m_impl->fluid_volume; }

double SurfelCorrection::MissingFluidVolume() const {
  return m_impl->missing_fluid_volume;
}

std::array<double, 3> SurfelCorrection::MomentCenter() const {
  return m_impl->moment_center;
}

std::array<double, 3> SurfelCorrection::LocalBodyImpulse() const {
  return m_impl->body_impulse;
}

std::array<double, 3> SurfelCorrection::LocalBodyTorqueImpulse() const {
  return m_impl->body_torque_impulse;
}

std::array<double, 3> SurfelCorrection::AccumulatedLocalBodyImpulse() const {
  return m_impl->accumulated_body_impulse;
}

std::array<double, 3>
SurfelCorrection::AccumulatedLocalBodyTorqueImpulse() const {
  return m_impl->accumulated_body_torque_impulse;
}

void SurfelCorrection::SetCollectLoads(bool collect_loads) {
  m_impl->gpu_bounce->SetCollectLoads(collect_loads);
  m_impl->collect_loads = collect_loads;
}

void SurfelCorrection::ResetAccumulatedLoad() {
  m_impl->accumulated_body_impulse = {};
  m_impl->accumulated_body_torque_impulse = {};
}

} // namespace lbm3d::ibm
