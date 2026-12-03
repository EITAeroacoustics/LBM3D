#include "SurfelCorrection.H"

#include "SurfelBounce.H"
#include "SurfelBounceRoutes.H"
#include "SurfelDirectPlan.H"
#include "SurfelGather.H"
#include "SurfelGpuSampler.H"
#include "SurfelSlotRoutes.H"
#include "SurfelSlotValues.H"
#include "SurfelSweptExchange.H"
#include "SurfelVolumeExchange.H"

#include <D3Q19.H>

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <utility>
#include <vector>

namespace lbm3d::ibm {
namespace {

struct WriteJob {
  std::array<int, 3> cell;
  int component;
  double population;
  double rest_weight;
};

struct WriteLocation {
  std::array<int, 3> cell;
  int component;
  int box;
};

std::vector<WriteLocation>
BuildWriteLocations(std::vector<DirectTransportRecord> const& direct,
                    bool odd_step, amrex::BoxArray const& boxes,
                    amrex::DistributionMapping const& mapping) {
  using SlotKey = std::pair<std::array<int, 3>, int>;
  std::map<SlotKey, int> by_slot;
  int const rank = amrex::ParallelDescriptor::MyProc();
  for (auto const& record : direct) {
    auto const& cell = odd_step ? record.target_cell : record.source_cell;
    int const component =
        odd_step ? record.direction : d3q19::opposite[record.direction];
    amrex::IntVect const index(AMREX_D_DECL(cell[0], cell[1], cell[2]));
    auto const intersections = boxes.intersections(amrex::Box(index, index));
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        intersections.size() == 1 &&
            mapping[intersections.front().first] == rank,
        "Surfel AA slot must belong to the local rank.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        by_slot.emplace(SlotKey{cell, component}, intersections.front().first)
            .second,
        "Each Surfel target population needs one direct writer.");
  }
  std::vector<WriteLocation> locations;
  locations.reserve(by_slot.size());
  for (auto const& [slot, box] : by_slot) {
    locations.push_back({slot.first, slot.second, box});
  }
  return locations;
}

void WriteSlotValues(DistributionFab& state,
                     std::vector<SurfelSlotValue> const& values,
                     std::vector<WriteLocation> const& locations,
                     amrex::Gpu::DeviceVector<WriteJob>& device_jobs) {
  auto const& boxes = state.boxArray();
  AMREX_ALWAYS_ASSERT(values.size() == locations.size());
  std::vector<std::vector<WriteJob>> by_box(boxes.size());
  for (int index = 0; index < values.size(); ++index) {
    auto const& value = values[index];
    auto const& location = locations[index];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        value.slot_cell == location.cell &&
            value.slot_component == location.component,
        "Surfel AA slot order changed after route construction.");
    double const weight =
        double(d3q19::weight_numerators[value.direction]) / 36.0;
    by_box[location.box].push_back(
        {value.slot_cell, value.slot_component, value.population, weight});
  }
  std::vector<int> offsets(boxes.size() + 1);
  std::vector<WriteJob> ordered;
  ordered.reserve(values.size());
  for (int box = 0; box < boxes.size(); ++box) {
    ordered.insert(ordered.end(), by_box[box].begin(), by_box[box].end());
    offsets[box + 1] = ordered.size();
  }
  device_jobs.resize(ordered.size());
  amrex::Gpu::streamSynchronizeAll();
  if (!ordered.empty()) {
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, ordered.begin(), ordered.end(),
                     device_jobs.begin());
  }
  for (amrex::MFIter mfi(state, false); mfi.isValid(); ++mfi) {
    int const begin = offsets[mfi.index()];
    int const count = offsets[mfi.index() + 1] - begin;
    if (count == 0) {
      continue;
    }
    auto const data = state[mfi].array();
    auto const* jobs = device_jobs.data() + begin;
    amrex::ParallelFor(count, [=] AMREX_GPU_DEVICE(int index) noexcept {
      auto const& job = jobs[index];
      data(job.cell[0], job.cell[1], job.cell[2], job.component) =
          EncodePopulation(job.population, job.rest_weight);
    });
  }
  amrex::Gpu::streamSynchronizeAll();
}

} // namespace

struct SurfelCorrection::Impl {
  explicit Impl(std::vector<SurfelBoxData> local, amrex::BoxArray const& boxes,
                amrex::DistributionMapping const& mapping,
                amrex::Geometry const& geometry)
      : local_boxes(std::move(local)), geometry(geometry),
        gather_plan(BuildSurfelGatherPlan(local_boxes, boxes, mapping)) {
    auto const nearby =
        ExchangeSurfelCellVolumes(local_boxes, boxes, mapping, geometry);
    auto const swept = ExchangeSurfelSweptVolumes(local_boxes, gather_plan);
    direct = BuildSurfelDirectPlan(nearby, swept, boxes, mapping, geometry);
    odd_direct = BuildOddDirectRoutePlan(direct, boxes, mapping, geometry);
    even_write_locations = BuildWriteLocations(direct, false, boxes, mapping);
    odd_write_locations =
        BuildWriteLocations(odd_direct.records, true, boxes, mapping);
    even_bounce = BuildSurfelBounceRoutePlan(local_boxes, boxes, mapping,
                                             geometry, false);
    odd_bounce =
        BuildSurfelBounceRoutePlan(local_boxes, boxes, mapping, geometry, true);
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
    fluid_volume = geometry.Domain().numPts() * cell_volume - local_missing;
  }

  std::vector<SurfelBoxData> local_boxes;
  amrex::Geometry geometry;
  SurfelGatherPlan gather_plan;
  std::vector<DirectTransportRecord> direct;
  OddDirectRoutePlan odd_direct;
  std::vector<WriteLocation> even_write_locations;
  std::vector<WriteLocation> odd_write_locations;
  SurfelBounceRoutePlan even_bounce;
  SurfelBounceRoutePlan odd_bounce;
  std::vector<SurfelRequest> direct_requests;
  std::vector<int> direct_sample_indices;
  std::array<double, 3> moment_center{};
  std::unique_ptr<SurfelGpuSampler> support_sampler;
  std::unique_ptr<SurfelGpuSampler> direct_sampler;
  std::unique_ptr<SurfelGpuSampler> special_sampler;
  std::vector<SurfelRequest> special_requests;
  std::vector<double> missing_volumes;
  double fluid_volume = 0.0;
  std::array<double, 3> body_impulse{};
  std::array<double, 3> body_torque_impulse{};
  amrex::Gpu::DeviceVector<WriteJob> device_jobs;
  std::vector<SurfelSlotValue> slot_values;
  bool next_even = true;
  bool prepared_even = false;
  bool prepared = false;
};

SurfelCorrection::SurfelCorrection(std::vector<SurfelBoxData> local_boxes,
                                   amrex::BoxArray const& boxes,
                                   amrex::DistributionMapping const& mapping,
                                   amrex::Geometry const& geometry)
    : m_impl(std::make_unique<Impl>(std::move(local_boxes), boxes, mapping,
                                    geometry)) {}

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
  auto const bounce = ComputeNoSlipBounce(state.local_boxes, state.gather_plan,
                                          support_samples, state.moment_center);
  state.body_impulse = bounce.body_impulse;
  state.body_torque_impulse = bounce.body_torque_impulse;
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
    state.slot_values = AssembleSurfelSlotValues(
        state.direct, source_post_collision, routed, false);
  } else {
    auto routed = RouteSurfelBounceMass(state.odd_bounce, bounce.contributions,
                                        state.geometry);
    auto odd_post =
        RouteOddDirectPostCollision(state.odd_direct, source_post_collision);
    state.slot_values = AssembleSurfelSlotValues(state.odd_direct.records,
                                                 odd_post, routed, true);
  }
  state.prepared = true;
}

void SurfelCorrection::Apply(DistributionFab& next_state, bool old_step_even) {
  auto& state = *m_impl;
  AMREX_ALWAYS_ASSERT(state.prepared);
  AMREX_ALWAYS_ASSERT(state.prepared_even == old_step_even);
  WriteSlotValues(next_state, state.slot_values,
                  old_step_even ? state.even_write_locations
                                : state.odd_write_locations,
                  state.device_jobs);
  state.slot_values.clear();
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

std::array<double, 3> SurfelCorrection::MomentCenter() const {
  return m_impl->moment_center;
}

std::array<double, 3> SurfelCorrection::LocalBodyImpulse() const {
  return m_impl->body_impulse;
}

std::array<double, 3> SurfelCorrection::LocalBodyTorqueImpulse() const {
  return m_impl->body_torque_impulse;
}

} // namespace lbm3d::ibm
