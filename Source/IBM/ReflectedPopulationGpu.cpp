#include "ReflectedPopulationGpu.H"
#include "ReflectedSampleIndex.H"

#include <BodyLookup.H>
#include <D3Q19.H>

#include <AMReX_Gpu.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuReduce.H>
#include <BoundaryPlan.H>
#include <AMReX_Math.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

namespace lbm3d::ibm {
namespace {

using CellIndex = case_io::CellIndex;
constexpr int load_chunk_size = 32;
constexpr double route_closure_roundoff_ulps = 64.0;

template <typename T>
void CopyToDevice(std::vector<T> const& host,
                  amrex::Gpu::DeviceVector<T>& device) {
  device.resize(host.size());
  if (!host.empty()) {
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, host.begin(), host.end(),
                     device.begin());
  }
}

int CheckedCount(std::size_t size) {
  if (size > std::size_t(std::numeric_limits<int>::max())) {
    throw std::invalid_argument(
        "Reflected population plan exceeds GPU index range.");
  }
  return static_cast<int>(size);
}

} // namespace

ReflectedPopulationGpu::ReflectedPopulationGpu(
    std::vector<case_io::TransportSourceData> sources,
    std::vector<case_io::GradientStencilData> gradients,
    std::vector<CellIndex> const& cells)
    : ReflectedPopulationGpu(std::move(sources), std::move(gradients),
                             detail::ReflectedSampleIndex(cells)) {}

ReflectedPopulationGpu::ReflectedPopulationGpu(
    std::vector<case_io::TransportSourceData> sources,
    std::vector<case_io::GradientStencilData> gradients,
    detail::ReflectedSampleIndex const& cells)
    : m_cell_count(cells.size()) {
  static_assert(std::is_trivially_copyable_v<SourceJob>);
  static_assert(std::is_trivially_copyable_v<NeighborJob>);
  static_assert(std::is_trivially_copyable_v<RouteFlags>);
  static_assert(std::is_trivially_copyable_v<ReflectedSourceMass>);
  static_assert(std::is_trivially_copyable_v<BodyLoadPartial>);

  if (!cells.Unique())
    throw std::invalid_argument("Duplicate reflected population sample cell.");
  auto sample_index = [&](CellIndex const& cell) {
    int const found = cells.Find(cell);
    if (found < 0) {
      throw std::invalid_argument(
          "Reflected transport sample cell=(" + std::to_string(cell[0]) + "," +
          std::to_string(cell[1]) + "," + std::to_string(cell[2]) +
          ") is missing; check the source and gradient sample requests.");
    }
    return found;
  };
  std::sort(gradients.begin(), gradients.end(),
            [](auto const& a, auto const& b) {
              return a.source_cell < b.source_cell;
            });
  std::size_t neighbor_count = 0;
  for (auto& gradient : gradients) {
    std::sort(gradient.neighbors.begin(), gradient.neighbors.end(),
              [](auto const& left, auto const& right) {
                return left.cell < right.cell;
              });
    neighbor_count += gradient.neighbors.size();
  }
  if (std::adjacent_find(gradients.begin(), gradients.end(),
                         [](auto const& a, auto const& b) {
                           return a.source_cell == b.source_cell;
                         }) != gradients.end())
    throw std::invalid_argument("Duplicate reflected population gradient.");
  std::sort(sources.begin(), sources.end(),
            [](auto const& left, auto const& right) {
              return std::tie(left.source_cell, left.incoming_direction) <
                     std::tie(right.source_cell, right.incoming_direction);
            });

  std::vector<SourceJob> jobs;
  std::vector<NeighborJob> neighbors;
  std::size_t path_count = 0;
  for (auto const& source : sources)
    path_count += source.targets.size();
  CheckedCount(path_count);
  std::vector<double> volumes(path_count);
  std::array<std::vector<double>, 3> moments;
  for (auto& component : moments)
    component.resize(path_count);
  std::vector<RouteFlags> flags(path_count);
  neighbors.reserve(neighbor_count);
  auto stencil = gradients.begin();
  jobs.reserve(sources.size());
  m_source_keys.reserve(sources.size());
  m_route_offsets.reserve(sources.size() + 1);
  m_route_offsets.push_back(0);
  std::size_t paths_planned = 0;
  std::size_t group_base = 0;
  for (auto& source : sources) {
    if (!m_source_keys.empty() &&
        m_source_keys.back().cell == source.source_cell &&
        m_source_keys.back().incoming_direction == source.incoming_direction) {
      throw std::invalid_argument("Duplicate reflected population source.");
    }
    if (source.incoming_direction <= 0 ||
        source.incoming_direction >= d3q19::ndir ||
        !std::isfinite(source.fluid.volume) || source.fluid.volume <= 0.0 ||
        !std::isfinite(source.hit.volume) || source.hit.volume < 0.0 ||
        source.targets.empty()) {
      throw std::invalid_argument("Invalid reflected population source.");
    }
    while (stencil != gradients.end() &&
           stencil->source_cell < source.source_cell)
      ++stencil;
    if (stencil == gradients.end() ||
        stencil->source_cell != source.source_cell) {
      throw std::invalid_argument("Reflected source has no gradient stencil.");
    }
    SourceJob job{};
    job.cell_index = sample_index(source.source_cell);
    job.incoming_direction = source.incoming_direction;
    job.first_neighbor = CheckedCount(neighbors.size());
    // Within a warp, pack equal-length rows column by column, shortest
    // first. Only route addresses change. Sources and target slots retain
    // their original order, and no lanes are allocated for missing paths.
    constexpr std::size_t width = 32;
    auto const row = jobs.size();
    auto const begin = row - row % width;
    if (row == begin)
      group_base = paths_planned;
    std::size_t first = group_base;
    for (auto i = begin; i < std::min(begin + width, sources.size()); ++i) {
      // Earlier rows have already released their host path lists.
      auto const count = i < row ? std::size_t(jobs[i].route_count)
                                 : sources[i].targets.size();
      if (count < source.targets.size())
        first += count;
      else if (count == source.targets.size()) {
        first += i < row;
        ++job.route_stride;
      }
    }
    job.first_route = CheckedCount(first);
    job.route_count = CheckedCount(source.targets.size());
    job.first_output = CheckedCount(m_route_keys.size());
    paths_planned += source.targets.size();
    job.fluid_volume = source.fluid.volume;
    for (int axis = 0; axis < 3; ++axis) {
      job.fluid_centroid[axis] =
          source.fluid.first_moment[axis] / job.fluid_volume;
      job.hit_first_moment[axis] = source.hit.first_moment[axis];
      job.source_coefficient[axis] = stencil->source_coefficient[axis];
    }
    for (int index = 0; index < 6; ++index) {
      job.hit_second_moment[index] = source.hit_second_moment[index];
    }
    // Directions are contiguous by source cell. Share geometry only,
    // retaining the ordered, per-direction population reads in the kernel.
    if (!jobs.empty() && m_source_keys.back().cell == source.source_cell) {
      job.first_neighbor = jobs.back().first_neighbor;
      job.neighbor_count = jobs.back().neighbor_count;
    } else {
      for (auto const& neighbor : stencil->neighbors) {
        NeighborJob entry{};
        entry.cell_index = sample_index(neighbor.cell);
        for (int axis = 0; axis < 3; ++axis) {
          entry.coefficient[axis] = neighbor.coefficient[axis];
        }
        neighbors.push_back(entry);
      }
      job.neighbor_count = CheckedCount(neighbors.size()) - job.first_neighbor;
    }

    std::stable_sort(
        source.targets.begin(), source.targets.end(),
        [](auto const& left, auto const& right) {
          return std::tie(left.target_cell, left.outgoing_direction) <
                 std::tie(right.target_cell, right.outgoing_direction);
        });
    double routed_volume = 0.0;
    double reflected_volume = 0.0;
    for (int path = 0; path < job.route_count; ++path) {
      auto const& target = source.targets[path];
      int const slot = job.first_route + path * job.route_stride;
      if (!std::isfinite(target.moment.volume) || target.moment.volume <= 0.0 ||
          (target.outgoing_direction != source.incoming_direction &&
           target.outgoing_direction !=
               d3q19::opposite[source.incoming_direction])) {
        throw std::invalid_argument("Invalid reflected population route.");
      }
      // A direction can reach the same target through several distinct
      // bounce counts. One thread owns all of this source's path integrals.
      bool const same_target =
          path > 0 && m_route_keys.back().target_cell == target.target_cell &&
          m_route_keys.back().outgoing_direction == target.outgoing_direction;
      if (!same_target) {
        m_route_keys.push_back({source.source_cell, source.incoming_direction,
                                target.target_cell, target.outgoing_direction});
      } else {
        flags[slot - job.route_stride].last_for_target = 0;
      }
      volumes[slot] = target.moment.volume;
      flags[slot].last_for_target = 1;
      flags[slot].reflected =
          target.outgoing_direction != source.incoming_direction;
      for (int axis = 0; axis < 3; ++axis) {
        // Both limiter and mass passes use this fixed offset. Match the
        // device's fused subtraction without changing the raw wall moments.
        moments[axis][slot] = std::fma(-volumes[slot], job.fluid_centroid[axis],
                                       target.moment.first_moment[axis]);
      }
      routed_volume += volumes[slot];
      if (flags[slot].reflected) {
        reflected_volume += volumes[slot];
      }
    }
    double const volume_tolerance =
        route_closure_roundoff_ulps * std::numeric_limits<double>::epsilon() *
        (source.targets.size() + 1) * source.fluid.volume;
    if (std::abs(routed_volume - source.fluid.volume) > volume_tolerance ||
        std::abs(reflected_volume - source.hit.volume) > volume_tolerance) {
      throw std::invalid_argument(
          "Reflected source route volumes do not close.");
    }
    // Path moments are now in the compact route table.
    decltype(source.targets)().swap(source.targets);
    jobs.push_back(job);
    m_source_keys.push_back({source.source_cell, source.incoming_direction});
    m_route_offsets.push_back(CheckedCount(m_route_keys.size()));
  }
  decltype(sources)().swap(sources);
  decltype(gradients)().swap(gradients);
  CopyToDevice(jobs, m_jobs);
  CopyToDevice(neighbors, m_neighbors);
  CopyToDevice(volumes, m_route_volumes);
  for (int axis = 0; axis < 3; ++axis)
    CopyToDevice(moments[axis], m_route_moments[axis]);
  CopyToDevice(flags, m_route_flags);
  m_route_masses.resize(m_route_keys.size());
  m_first_failure.resize(1);
  m_host_first_failure.resize(1);
}

void ReflectedPopulationGpu::ReserveLoads() {
  if (m_jobs.empty() || !m_load_moments.empty())
    return;
  // Keep the original index space for both total and per-body chunks.
  std::vector<LoadGeometry> geometry(m_source_keys.size());
  for (std::size_t i = 0; i < geometry.size(); ++i) {
    auto const& key = m_source_keys[i];
    int const q = key.incoming_direction;
    auto& entry = geometry[i];
    for (int d = 0; d < 3; ++d)
      entry.source_cell[d] = key.cell[d];
    entry.velocity[0] = static_cast<signed char>(d3q19::cx[q]);
    entry.velocity[1] = static_cast<signed char>(d3q19::cy[q]);
    entry.velocity[2] = static_cast<signed char>(d3q19::cz[q]);
  }
  CopyToDevice(geometry, m_load_geometry);
  m_load_moments.resize(m_jobs.size());
  m_load_partials.resize(1 + (m_jobs.size() - 1) / load_chunk_size);
  m_load_total.resize(1);
  m_host_load.resize(1);
}

void ReflectedPopulationGpu::ReleaseRouteMetadata() {
  std::vector<ReflectedRouteKey>().swap(m_route_keys);
  std::vector<int>().swap(m_route_offsets);
}

ReflectedPopulationGpuResult const& ReflectedPopulationGpu::Compute(
    std::vector<PostCollisionCellValues> const& values,
    bool include_source_masses) {
  amrex::Gpu::DeviceVector<PostCollisionCellValues> device_values;
  CopyToDevice(values, device_values);
  Evaluate(device_values, include_source_masses ? SourceOutput::HostReference
                                                : SourceOutput::Loads);
  m_result.route_masses.resize(m_route_masses.size());
  if (!m_route_masses.empty()) {
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, m_route_masses.begin(),
                     m_route_masses.end(), m_result.route_masses.begin());
  }
  return m_result;
}

amrex::Gpu::DeviceVector<double> const& ReflectedPopulationGpu::ComputeDevice(
    amrex::Gpu::DeviceVector<PostCollisionCellValues> const& values,
    SourceOutput output) {
  Evaluate(values, output);
  return m_route_masses;
}

void ReflectedPopulationGpu::Evaluate(
    amrex::Gpu::DeviceVector<PostCollisionCellValues> const& values,
    SourceOutput mode) {
  bool const include_source_masses = mode == SourceOutput::HostReference;
  if (values.size() != m_cell_count) {
    throw std::invalid_argument(
        "Reflected population values do not match the sample cell list.");
  }
  m_loads_valid = false;
  if (m_jobs.empty()) {
    m_result.source_masses.clear();
    m_loads_valid = true;
    return;
  }
  auto const* jobs = m_jobs.data();
  auto const* neighbors = m_neighbors.data();
  auto const* volumes = m_route_volumes.data();
  amrex::GpuArray<double const*, 3> moments{};
  for (int axis = 0; axis < 3; ++axis)
    moments[axis] = m_route_moments[axis].data();
  auto const* flags = m_route_flags.data();
  auto const* samples = values.data();
  auto* route_masses = m_route_masses.data();
  bool const save = mode != SourceOutput::RoutesOnly;
  if (save)
    ReserveLoads();
  auto* load_moments = save ? m_load_moments.data() : nullptr;
  if (include_source_masses)
    m_source_masses.resize(m_jobs.size());
  auto* source_masses =
      include_source_masses ? m_source_masses.data() : nullptr;
  auto* first_failure = m_first_failure.data();
  int const source_count = CheckedCount(m_jobs.size());
  m_host_first_failure[0] = Failure(source_count) << 8;
  // The sample, route kernel and pinned status transfers share the
  // current stream. Complete it before inspecting or reusing host storage.
  amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, m_host_first_failure.begin(),
                        m_host_first_failure.end(), m_first_failure.begin());
  auto eval = [=] AMREX_GPU_DEVICE(SourceJob const& job,
                                   int source_index) noexcept {
    int const q = job.incoming_direction;
    double const mean = samples[job.cell_index].populations[q];
    if (!(mean >= 0.0) || !amrex::Math::isfinite(mean)) {
      amrex::Gpu::Atomic::Min(first_failure,
                              (Failure(source_index) << 8) | 1ULL);
      return;
    }
    double slope[3];
    for (int axis = 0; axis < 3; ++axis) {
      slope[axis] = job.source_coefficient[axis] * mean;
    }
    for (int index = 0; index < job.neighbor_count; ++index) {
      NeighborJob const& neighbor = neighbors[job.first_neighbor + index];
      double const value = samples[neighbor.cell_index].populations[q];
      if (!(value >= 0.0) || !amrex::Math::isfinite(value)) {
        amrex::Gpu::Atomic::Min(first_failure,
                                (Failure(source_index) << 8) | 1ULL);
        return;
      }
      for (int axis = 0; axis < 3; ++axis) {
        slope[axis] += neighbor.coefficient[axis] * value;
      }
    }
    double limiter = 1.0;
    for (int index = 0; index < job.route_count; ++index) {
      int const slot = job.first_route + index * job.route_stride;
      double correction = 0.0;
      for (int axis = 0; axis < 3; ++axis) {
        correction += slope[axis] * moments[axis][slot];
      }
      if (correction < 0.0) {
        double const bound = volumes[slot] * mean / -correction;
        limiter = bound < limiter ? bound : limiter;
      }
    }
    if (limiter < 1.0 && limiter > 0.0) {
      limiter = ::nextafter(limiter, 0.0);
    }
    double reflected_mass = 0.0;
    double target_mass = 0.;
    double routed_mass = 0.;
    int output_slot = job.first_output;
    for (int index = 0; index < job.route_count; ++index) {
      int const slot = job.first_route + index * job.route_stride;
      double correction = 0.0;
      for (int axis = 0; axis < 3; ++axis) {
        correction += slope[axis] * moments[axis][slot];
      }
      double const mass = volumes[slot] * mean + limiter * correction;
      if (!(mass >= 0.0)) {
        amrex::Gpu::Atomic::Min(first_failure,
                                (Failure(source_index) << 8) | 2ULL);
        return;
      }
      target_mass += mass;
      if (flags[slot].last_for_target) {
        route_masses[output_slot++] = target_mass;
        // Accumulate only completed groups, in the original FP64 output
        // order.
        routed_mass += target_mass;
        target_mass = 0.;
      }
      if (flags[slot].reflected) {
        reflected_mass += mass;
      }
    }
    ReflectedSourceMass output;
    output.limiter = limiter;
    output.source_mass = job.fluid_volume * mean;
    output.reflected_mass = reflected_mass;
    double const second[3][3]{
        {job.hit_second_moment[0], job.hit_second_moment[1],
         job.hit_second_moment[2]},
        {job.hit_second_moment[1], job.hit_second_moment[3],
         job.hit_second_moment[4]},
        {job.hit_second_moment[2], job.hit_second_moment[4],
         job.hit_second_moment[5]}};
    for (int axis = 0; axis < 3; ++axis) {
      double first_mass_moment = job.hit_first_moment[axis] * mean;
      for (int component = 0; component < 3; ++component) {
        first_mass_moment +=
            limiter * slope[component] *
            (second[axis][component] -
             job.fluid_centroid[component] * job.hit_first_moment[axis]);
      }
      output.reflected_first_mass_moment[axis] = first_mass_moment;
    }
    if (load_moments)
      load_moments[source_index] = LoadMoments{
          output.reflected_mass, output.reflected_first_mass_moment};
    if (source_masses)
      source_masses[source_index] = output;
    if (!amrex::Math::isfinite(output.source_mass) ||
        !amrex::Math::isfinite(output.reflected_mass) ||
        output.reflected_mass < 0.0) {
      amrex::Gpu::Atomic::Min(first_failure,
                              (Failure(source_index) << 8) | 3ULL);
      return;
    }
    for (double const moment : output.reflected_first_mass_moment) {
      if (!amrex::Math::isfinite(moment)) {
        amrex::Gpu::Atomic::Min(first_failure,
                                (Failure(source_index) << 8) | 4ULL);
        return;
      }
    }
    double const tolerance = route_closure_roundoff_ulps *
                             std::numeric_limits<double>::epsilon() *
                             (job.route_count + 1) * output.source_mass;
    if (::fabs(routed_mass - output.source_mass) > tolerance) {
      amrex::Gpu::Atomic::Min(first_failure,
                              (Failure(source_index) << 8) | 5ULL);
    }
  };
  lbm3d::detail::SubmitBoundaryJobs(jobs, source_count, eval);
  if (include_source_masses) {
    m_host_source_masses.resize(m_source_masses.size());
    amrex::Gpu::copyAsync(amrex::Gpu::deviceToHost, m_source_masses.begin(),
                          m_source_masses.end(), m_host_source_masses.begin());
  }
  amrex::Gpu::copyAsync(amrex::Gpu::deviceToHost, m_first_failure.begin(),
                        m_first_failure.end(), m_host_first_failure.begin());
  amrex::Gpu::streamSynchronize();

  auto const failure = m_host_first_failure[0];
  int const failed_source = int(failure >> 8);
  if (failed_source != source_count) {
    int const reason_code = int(failure & 0xffULL);
    char const* reason =
        reason_code <= 2   ? "Invalid postcollision population or route mass"
        : reason_code == 3 ? "Invalid reflected source hit mass"
        : reason_code == 4 ? "Invalid reflected source hit moment"
                           : "Reflected source population mass does not close";
    auto const& source = m_source_keys[failed_source];
    throw std::runtime_error(
        std::string(reason) + " at source " + std::to_string(failed_source) +
        " cell=(" + std::to_string(source.cell[0]) + "," +
        std::to_string(source.cell[1]) + "," + std::to_string(source.cell[2]) +
        ") q=" + std::to_string(source.incoming_direction) +
        "; check local populations and the Surfel "
        "transport plan.");
  }
  if (include_source_masses) {
    m_result.source_masses.assign(m_host_source_masses.begin(),
                                  m_host_source_masses.end());
  } else {
    m_result.source_masses.clear();
  }
  m_loads_valid = save;
}

namespace {
template <class Partial>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE void
AddImpulse(Partial& partial, ReflectedPopulationGpu::LoadGeometry const& job,
           ReflectedPopulationGpu::LoadMoments const& mass,
           amrex::GpuArray<double, 3> const& prob_lo,
           amrex::GpuArray<double, 3> const& cell_size,
           amrex::GpuArray<int, 3> const& domain_lower,
           amrex::GpuArray<double, 3> const& center) noexcept {

  double radius_moment[3];
  for (int axis = 0; axis < 3; ++axis) {
    double const source_lower =
        prob_lo[axis] +
        (job.source_cell[axis] - domain_lower[axis]) * cell_size[axis];
    radius_moment[axis] = (source_lower - center[axis]) * mass.reflected_mass +
                          mass.reflected_first_mass_moment[axis];
    partial.impulse[axis] += 2.0 * job.velocity[axis] * mass.reflected_mass;
  }
  partial.torque_impulse[0] += 2.0 * (radius_moment[1] * job.velocity[2] -
                                      radius_moment[2] * job.velocity[1]);
  partial.torque_impulse[1] += 2.0 * (radius_moment[2] * job.velocity[0] -
                                      radius_moment[0] * job.velocity[2]);
  partial.torque_impulse[2] += 2.0 * (radius_moment[0] * job.velocity[1] -
                                      radius_moment[1] * job.velocity[0]);
}

// One block per output. A null range table denotes the rank-wide total.
// Keep the first-stage chunks intact, then combine them with a fixed FP64
// reduction tree. All lanes participate, even for an empty local body.
void ReduceLoadChunks(ReflectedPopulationGpu::BodyLoadPartial const* partials,
                      int chunk_count,
                      ReflectedPopulationGpu::LoadRange const* ranges,
                      int outputs,
                      ReflectedPopulationGpu::BodyLoadPartial* totals) {
  constexpr int threads = 256;
  amrex::launch<threads>(
      outputs, amrex::Gpu::gpuStream(), [=] AMREX_GPU_DEVICE() noexcept {
        int const body = blockIdx.x;
        auto const range =
            ranges ? ranges[body]
                   : ReflectedPopulationGpu::LoadRange{0, chunk_count};
        ReflectedPopulationGpu::BodyLoadPartial sum{};
        for (amrex::Long i = amrex::Long(range.first) + threadIdx.x;
             i < range.end; i += threads) {
          for (int d = 0; d < 3; ++d) {
            sum.impulse[d] += partials[i].impulse[d];
            sum.torque_impulse[d] += partials[i].torque_impulse[d];
          }
        }
        for (int d = 0; d < 3; ++d) {
          sum.impulse[d] = amrex::Gpu::blockReduceSum(sum.impulse[d]);
          sum.torque_impulse[d] =
              amrex::Gpu::blockReduceSum(sum.torque_impulse[d]);
        }
        if (threadIdx.x == 0)
          totals[body] = sum;
      });
}
} // namespace

void ReflectedPopulationGpu::PlanBodyLoads(
    std::vector<BodyRegion> const& bodies) {
  if (bodies.empty())
    return;
  ValidateBodyRegions(bodies);
  ReserveLoads();
  int const count = CheckedCount(m_source_keys.size());
  // A sole body covers the validated source sequence in exactly the same
  // order and chunk boundaries as the total. No second device plan is needed.
  if (bodies.size() == 1) {
    for (auto const& key : m_source_keys)
      if (!bodies.front().support.contains(amrex::IntVect(key.cell)))
        throw std::invalid_argument("EB2 source outside named body supports");
    m_planned_bodies = 1;
    return;
  }
  CheckedCount(bodies.size());
  std::vector<int> owners(count), cursor(bodies.size());
  {
    grid::BodyLookup lookup(bodies);
    for (int i = 0; i < count; ++i) {
      int const owner = lookup.Find(m_source_keys[i].cell);
      if (owner < 0)
        throw std::invalid_argument("EB2 source outside named body supports");
      owners[i] = owner;
      ++cursor[owner];
    }
  }
  m_planned_bodies = bodies.size();

  std::vector<LoadRange> chunks, ranges;
  ranges.reserve(bodies.size());
  int end = 0;
  for (int& size : cursor) {
    int const first = end;
    end += size;
    size = first;
    int const offset = CheckedCount(chunks.size());
    for (int i = first; i < end;) {
      int const next = i + std::min(load_chunk_size, end - i);
      chunks.push_back({i, next});
      i = next;
    }
    ranges.push_back({offset, CheckedCount(chunks.size())});
  }
  // Stable scatter preserves the source order within each body chunk.
  std::vector<int> indices(count);
  for (int i = 0; i < count; ++i)
    indices[cursor[owners[i]]++] = i;
  CopyToDevice(indices, m_body_indices);
  CopyToDevice(chunks, m_body_chunks);
  CopyToDevice(ranges, m_body_ranges);
  m_body_totals.resize(bodies.size());
  m_host_bodies.resize(bodies.size());
  m_load_partials.resize(chunks.size());
}

ReflectedBodyLoad ReflectedPopulationGpu::ReduceBodyLoad(
    amrex::Geometry const& geometry, std::array<double, 3> const& moment_center,
    std::span<double> loads) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_loads_valid, "Reflected body load needs this step's source masses.");
  AMREX_ALWAYS_ASSERT(loads.empty() || loads.size() == 6 * m_planned_bodies);
  ReflectedBodyLoad result;
  if (m_jobs.empty()) {
    return result;
  }
  amrex::GpuArray<double, 3> const prob_lo{
      geometry.ProbLo(0), geometry.ProbLo(1), geometry.ProbLo(2)};
  amrex::GpuArray<double, 3> const cell_size{
      geometry.CellSize(0), geometry.CellSize(1), geometry.CellSize(2)};
  amrex::GpuArray<int, 3> const domain_lower{geometry.Domain().smallEnd(0),
                                             geometry.Domain().smallEnd(1),
                                             geometry.Domain().smallEnd(2)};
  amrex::GpuArray<double, 3> const center{moment_center[0], moment_center[1],
                                          moment_center[2]};
  auto const* jobs = m_load_geometry.data();
  auto const* source_masses = m_load_moments.data();
  auto* partials = m_load_partials.data();
  // Both reductions reuse partials in stream order. Only their distinct
  // output buffers survive until the single host-consumption fence.
  if (!loads.empty() && m_planned_bodies > 1) {
    auto const* chunks = m_body_chunks.data();
    auto const* ranges = m_body_ranges.data();
    auto const* indices = m_body_indices.data();
    auto* totals = m_body_totals.data();
    amrex::ParallelFor(CheckedCount(m_body_chunks.size()),
                       [=] AMREX_GPU_DEVICE(int chunk) noexcept {
                         BodyLoadPartial part{};
                         for (int j = chunks[chunk].first;
                              j < chunks[chunk].end; ++j) {
                           int const i = indices[j];
                           AddImpulse(part, jobs[i], source_masses[i], prob_lo,
                                      cell_size, domain_lower, center);
                         }
                         partials[chunk] = part;
                       });
    ReduceLoadChunks(partials, CheckedCount(m_body_chunks.size()), ranges,
                     CheckedCount(m_body_ranges.size()), totals);
    amrex::Gpu::copyAsync(amrex::Gpu::deviceToHost, m_body_totals.begin(),
                          m_body_totals.end(), m_host_bodies.begin());
  }
  int const source_count = CheckedCount(m_jobs.size());
  int const chunk_count = 1 + (source_count - 1) / load_chunk_size;
  amrex::ParallelFor(chunk_count, [=] AMREX_GPU_DEVICE(int chunk) noexcept {
    BodyLoadPartial partial{};
    int const first = chunk * load_chunk_size;
    int const end = first + load_chunk_size < source_count
                        ? first + load_chunk_size
                        : source_count;
    for (int index = first; index < end; ++index) {
      AddImpulse(partial, jobs[index], source_masses[index], prob_lo, cell_size,
                 domain_lower, center);
    }
    partials[chunk] = partial;
  });
  ReduceLoadChunks(partials, chunk_count, nullptr, 1, m_load_total.data());
  amrex::Gpu::copyAsync(amrex::Gpu::deviceToHost, m_load_total.begin(),
                        m_load_total.end(), m_host_load.begin());
  amrex::Gpu::streamSynchronize();
  for (int axis = 0; axis < 3; ++axis) {
    result.impulse[axis] = m_host_load[0].impulse[axis];
    result.torque_impulse[axis] = m_host_load[0].torque_impulse[axis];
    if (!std::isfinite(result.impulse[axis]) ||
        !std::isfinite(result.torque_impulse[axis])) {
      throw std::runtime_error("Invalid reflected body load.");
    }
  }
  for (std::size_t i = 0; i < loads.size() / 6; ++i) {
    auto const& part =
        m_planned_bodies == 1 ? m_host_load[0] : m_host_bodies[i];
    for (int d = 0; d < 3; ++d) {
      loads[6 * i + d] += part.impulse[d];
      loads[6 * i + d + 3] += part.torque_impulse[d];
    }
  }
  return result;
}

} // namespace lbm3d::ibm
