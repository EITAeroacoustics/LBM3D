#include "ReflectedPopulationGpu.H"

#include <D3Q19.H>

#include <AMReX_Gpu.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Math.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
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
    std::vector<CellIndex> const& cells, BoundsMap const& bounds)
    : m_cell_count(cells.size()) {
  static_assert(std::is_trivially_copyable_v<SourceJob>);
  static_assert(std::is_trivially_copyable_v<NeighborJob>);
  static_assert(std::is_trivially_copyable_v<RouteJob>);
  static_assert(std::is_trivially_copyable_v<ReflectedSourceMass>);
  static_assert(std::is_trivially_copyable_v<BodyLoadPartial>);

  std::map<CellIndex, int> cell_indices;
  for (CellIndex const& cell : cells) {
    int const index = CheckedCount(cell_indices.size());
    if (!cell_indices.emplace(cell, index).second) {
      throw std::invalid_argument(
          "Duplicate reflected population sample cell.");
    }
  }
  auto sample_index = [&](CellIndex const& cell) {
    auto const found = cell_indices.find(cell);
    if (found == cell_indices.end()) {
      throw std::invalid_argument(
          "Reflected transport sample cell=(" + std::to_string(cell[0]) + "," +
          std::to_string(cell[1]) + "," + std::to_string(cell[2]) +
          ") is missing; check the source and gradient sample requests.");
    }
    return found->second;
  };
  std::map<CellIndex, case_io::GradientStencilData> stencils;
  for (auto& gradient : gradients) {
    std::sort(gradient.neighbors.begin(), gradient.neighbors.end(),
              [](auto const& left, auto const& right) {
                return left.cell < right.cell;
              });
    if (!stencils.emplace(gradient.source_cell, std::move(gradient)).second) {
      throw std::invalid_argument("Duplicate reflected population gradient.");
    }
  }
  std::sort(sources.begin(), sources.end(),
            [](auto const& left, auto const& right) {
              return std::tie(left.source_cell, left.incoming_direction) <
                     std::tie(right.source_cell, right.incoming_direction);
            });

  std::vector<DepartureBounds> ordered_bounds;
  if (!bounds.empty()) {
    if (bounds.size() != sources.size())
      throw std::invalid_argument("Incomplete EB2 departure bounds.");
    ordered_bounds.reserve(sources.size());
    for (auto const& source : sources)
      ordered_bounds.push_back(
          bounds.at({source.source_cell, source.incoming_direction}));
    CopyToDevice(ordered_bounds, m_bounds);
  }
  std::vector<SourceJob> jobs;
  std::vector<NeighborJob> neighbors;
  std::vector<RouteJob> routes;
  jobs.reserve(sources.size());
  m_source_keys.reserve(sources.size());
  m_route_offsets.reserve(sources.size() + 1);
  m_route_offsets.push_back(0);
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
    auto const stencil = stencils.find(source.source_cell);
    if (stencil == stencils.end()) {
      throw std::invalid_argument("Reflected source has no gradient stencil.");
    }
    SourceJob job{};
    job.cell_index = sample_index(source.source_cell);
    job.incoming_direction = source.incoming_direction;
    int const q = source.incoming_direction;
    int const velocity[3]{d3q19::cx[q], d3q19::cy[q], d3q19::cz[q]};
    for (int axis = 0; axis < 3; ++axis) {
      job.source_cell[axis] = source.source_cell[axis];
      job.velocity[axis] = velocity[axis];
    }
    job.first_neighbor = CheckedCount(neighbors.size());
    job.first_route = CheckedCount(routes.size());
    job.fluid_volume = source.fluid.volume;
    for (int axis = 0; axis < 3; ++axis) {
      job.fluid_first_moment[axis] = source.fluid.first_moment[axis];
      job.hit_first_moment[axis] = source.hit.first_moment[axis];
      job.source_coefficient[axis] = stencil->second.source_coefficient[axis];
    }
    for (int index = 0; index < 6; ++index) {
      job.hit_second_moment[index] = source.hit_second_moment[index];
    }
    for (auto const& neighbor : stencil->second.neighbors) {
      NeighborJob entry{};
      entry.cell_index = sample_index(neighbor.cell);
      for (int axis = 0; axis < 3; ++axis) {
        entry.coefficient[axis] = neighbor.coefficient[axis];
      }
      neighbors.push_back(entry);
    }
    job.neighbor_count = CheckedCount(neighbors.size()) - job.first_neighbor;

    std::stable_sort(
        source.targets.begin(), source.targets.end(),
        [](auto const& left, auto const& right) {
          return std::tie(left.target_cell, left.outgoing_direction) <
                 std::tie(right.target_cell, right.outgoing_direction);
        });
    double routed_volume = 0.0;
    double reflected_volume = 0.0;
    for (auto const& target : source.targets) {
      if (!std::isfinite(target.moment.volume) || target.moment.volume <= 0.0 ||
          (target.outgoing_direction != source.incoming_direction &&
           target.outgoing_direction !=
               d3q19::opposite[source.incoming_direction])) {
        throw std::invalid_argument("Invalid reflected population route.");
      }
      // A direction can reach the same target through several distinct
      // bounce counts. One thread owns all of this source's path integrals.
      bool const same_target =
          CheckedCount(routes.size()) > job.first_route &&
          m_route_keys.back().target_cell == target.target_cell &&
          m_route_keys.back().outgoing_direction == target.outgoing_direction;
      if (!same_target) {
        m_route_keys.push_back({source.source_cell, source.incoming_direction,
                                target.target_cell, target.outgoing_direction});
      }
      RouteJob entry{};
      entry.output_index = CheckedCount(m_route_keys.size()) - 1;
      entry.volume = target.moment.volume;
      entry.reflected = target.outgoing_direction != source.incoming_direction;
      for (int axis = 0; axis < 3; ++axis) {
        entry.first_moment[axis] = target.moment.first_moment[axis];
      }
      routes.push_back(entry);
      routed_volume += entry.volume;
      if (entry.reflected) {
        reflected_volume += entry.volume;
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
    job.route_count = CheckedCount(routes.size()) - job.first_route;
    jobs.push_back(job);
    m_source_keys.push_back({source.source_cell, source.incoming_direction});
    m_route_offsets.push_back(CheckedCount(m_route_keys.size()));
  }
  CopyToDevice(jobs, m_jobs);
  CopyToDevice(neighbors, m_neighbors);
  CopyToDevice(routes, m_routes);
  m_route_masses.resize(m_route_keys.size());
  m_source_masses.resize(jobs.size());
  m_status.resize(jobs.size());
  m_first_failure.resize(1);
  m_load_partials.resize((jobs.size() + load_chunk_size - 1) / load_chunk_size);
  if (!jobs.empty()) {
    m_load_total.resize(1);
    m_host_load.resize(1);
  }
  m_host_first_failure.resize(1);
  m_host_failure_reason.resize(1);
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
  Evaluate(device_values, include_source_masses);
  m_result.route_masses.resize(m_route_masses.size());
  if (!m_route_masses.empty()) {
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, m_route_masses.begin(),
                     m_route_masses.end(), m_result.route_masses.begin());
  }
  return m_result;
}

amrex::Gpu::DeviceVector<double> const& ReflectedPopulationGpu::ComputeDevice(
    amrex::Gpu::DeviceVector<PostCollisionCellValues> const& values) {
  Evaluate(values, false);
  return m_route_masses;
}

void ReflectedPopulationGpu::Evaluate(
    amrex::Gpu::DeviceVector<PostCollisionCellValues> const& values,
    bool include_source_masses) {
  if (m_bounds.empty())
    EvaluateSources<false>(values, include_source_masses);
  else if (!m_wall_trace.empty())
    EvaluateSources<true, true>(values, include_source_masses);
  else
    EvaluateSources<true>(values, include_source_masses);
}
template <bool guarded, bool capture>
void ReflectedPopulationGpu::EvaluateSources(
    amrex::Gpu::DeviceVector<PostCollisionCellValues> const& values,
    bool include_source_masses) {
  auto* trace = m_wall_trace.data();
  auto const* bounds = m_bounds.data();
  if (values.size() != m_cell_count) {
    throw std::invalid_argument(
        "Reflected population values do not match the sample cell list.");
  }
  m_has_computed = false;
  if (m_jobs.empty()) {
    m_result.source_masses.clear();
    m_has_computed = true;
    return;
  }
  auto const* jobs = m_jobs.data();
  auto const* neighbors = m_neighbors.data();
  auto const* routes = m_routes.data();
  auto const* samples = values.data();
  auto* route_masses = m_route_masses.data();
  auto* source_masses = m_source_masses.data();
  auto* status = m_status.data();
  auto* first_failure = m_first_failure.data();
  int const source_count = CheckedCount(m_jobs.size());
  m_host_first_failure[0] = source_count;
  amrex::Gpu::copy(amrex::Gpu::hostToDevice, m_host_first_failure.begin(),
                   m_host_first_failure.end(), m_first_failure.begin());
  amrex::ParallelFor(source_count, [=] AMREX_GPU_DEVICE(
                                       int source_index) noexcept {
    SourceJob const& job = jobs[source_index];
    int const q = job.incoming_direction;
    double const mean = samples[job.cell_index].populations[q];
    if (!(mean >= 0.0) || !amrex::Math::isfinite(mean)) {
      status[source_index] = 1;
      amrex::Gpu::Atomic::Min(first_failure, source_index);
      return;
    }
    double slope[3];
    double centroid[3];
    for (int axis = 0; axis < 3; ++axis) {
      slope[axis] = job.source_coefficient[axis] * mean;
      centroid[axis] = job.fluid_first_moment[axis] / job.fluid_volume;
    }
    for (int index = 0; index < job.neighbor_count; ++index) {
      NeighborJob const& neighbor = neighbors[job.first_neighbor + index];
      double const value = samples[neighbor.cell_index].populations[q];
      if (!(value >= 0.0) || !amrex::Math::isfinite(value)) {
        status[source_index] = 1;
        amrex::Gpu::Atomic::Min(first_failure, source_index);
        return;
      }
      for (int axis = 0; axis < 3; ++axis) {
        slope[axis] += neighbor.coefficient[axis] * value;
      }
    }
    double limiter = 1.0;
    double available = mean;
    if (guarded) {
      auto const& box = bounds[source_index];
      available = mean * (1. - 1024. * std::numeric_limits<double>::epsilon()) -
                  box.floor;
      if (!(available > 0.)) {
        status[source_index] = 6;
        amrex::Gpu::Atomic::Min(first_failure, source_index);
        return;
      }
      double delta = 0.;
      for (int axis = 0; axis < 3; ++axis)
        delta +=
            slope[axis] * (slope[axis] < 0 ? box.high[axis] : box.low[axis]);
      if (delta < -available)
        limiter = available / (-delta);
    }
    for (int index = 0; index < job.route_count; ++index) {
      RouteJob const& route = routes[job.first_route + index];
      double correction = 0.0;
      for (int axis = 0; axis < 3; ++axis) {
        correction += slope[axis] * (route.first_moment[axis] -
                                     route.volume * centroid[axis]);
      }
      if (correction < 0.0) {
        double const bound = route.volume * available / -correction;
        limiter = bound < limiter ? bound : limiter;
      }
    }
    if (limiter < 1.0 && limiter > 0.0) {
      limiter = ::nextafter(limiter, 0.0);
    }
    // Capture the exact limited reconstruction only for curved wall response.
    if (capture) {
      trace[4L * source_index] = mean;
      for (int axis = 0; axis < 3; ++axis)
        trace[4L * source_index + 1 + axis] = limiter * slope[axis];
    }
    double reflected_mass = 0.0;
    double target_mass = 0.;
    for (int index = 0; index < job.route_count; ++index) {
      RouteJob const& route = routes[job.first_route + index];
      double correction = 0.0;
      for (int axis = 0; axis < 3; ++axis) {
        correction += slope[axis] * (route.first_moment[axis] -
                                     route.volume * centroid[axis]);
      }
      double const mass = route.volume * mean + limiter * correction;
      if (!(mass >= 0.0)) {
        status[source_index] = 2;
        amrex::Gpu::Atomic::Min(first_failure, source_index);
        return;
      }
      target_mass += mass;
      if (index + 1 == job.route_count ||
          routes[job.first_route + index + 1].output_index !=
              route.output_index) {
        route_masses[route.output_index] = target_mass;
        target_mass = 0.;
      }
      if (route.reflected) {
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
        first_mass_moment += limiter * slope[component] *
                             (second[axis][component] -
                              centroid[component] * job.hit_first_moment[axis]);
      }
      output.reflected_first_mass_moment[axis] = first_mass_moment;
    }
    source_masses[source_index] = output;
    if (!amrex::Math::isfinite(output.source_mass) ||
        !amrex::Math::isfinite(output.reflected_mass) ||
        output.reflected_mass < 0.0) {
      status[source_index] = 3;
      amrex::Gpu::Atomic::Min(first_failure, source_index);
      return;
    }
    for (double const moment : output.reflected_first_mass_moment) {
      if (!amrex::Math::isfinite(moment)) {
        status[source_index] = 4;
        amrex::Gpu::Atomic::Min(first_failure, source_index);
        return;
      }
    }
    double routed_mass = 0.0;
    int const last_output =
        routes[job.first_route + job.route_count - 1].output_index;
    for (int route = routes[job.first_route].output_index; route <= last_output;
         ++route) {
      routed_mass += route_masses[route];
    }
    double const tolerance = route_closure_roundoff_ulps *
                             std::numeric_limits<double>::epsilon() *
                             (job.route_count + 1) * output.source_mass;
    if (::fabs(routed_mass - output.source_mass) > tolerance) {
      status[source_index] = 5;
      amrex::Gpu::Atomic::Min(first_failure, source_index);
    }
  });
  if (include_source_masses) {
    m_host_source_masses.resize(m_source_masses.size());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, m_source_masses.begin(),
                     m_source_masses.end(), m_host_source_masses.begin());
  }
  amrex::Gpu::copy(amrex::Gpu::deviceToHost, m_first_failure.begin(),
                   m_first_failure.end(), m_host_first_failure.begin());
  amrex::Gpu::streamSynchronizeAll();

  int const failed_source = m_host_first_failure[0];
  if (failed_source != source_count) {
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, m_status.begin() + failed_source,
                     m_status.begin() + failed_source + 1,
                     m_host_failure_reason.begin());
    amrex::Gpu::streamSynchronizeAll();
    int const reason_code = m_host_failure_reason[0];
    char const* reason =
        reason_code == 6 ? "Insufficient positive mean for EB2 storage reserve"
        : reason_code <= 2 ? "Invalid postcollision population or route mass"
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
  m_has_computed = true;
}

namespace {
template <class Partial, class Job>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE void
AddImpulse(Partial& partial, Job const& job, ReflectedSourceMass const& mass,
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
} // namespace

void ReflectedPopulationGpu::PlanBodyLoads(
    std::vector<BodyRegion> const& bodies) {
  if (bodies.empty())
    return;
  ValidateBodyRegions(bodies);
  std::vector<std::vector<int>> groups(bodies.size());
  for (int i = 0; i < CheckedCount(m_source_keys.size()); ++i) {
    auto const& c = m_source_keys[i].cell;
    auto owner =
        std::find_if(bodies.begin(), bodies.end(), [&](auto const& body) {
          return body.support.contains(amrex::IntVect(c[0], c[1], c[2]));
        });
    if (owner == bodies.end())
      throw std::invalid_argument("EB2 source outside named body supports");
    groups[owner - bodies.begin()].push_back(i);
  }
  std::vector<int> indices;
  std::vector<LoadRange> chunks, ranges;
  for (auto const& group : groups) {
    int const first = CheckedCount(indices.size());
    int const offset = CheckedCount(chunks.size());
    indices.insert(indices.end(), group.begin(), group.end());
    int const end = CheckedCount(indices.size());
    for (int i = first; i < end;) {
      int const next = i + std::min(load_chunk_size, end - i);
      chunks.push_back({i, next});
      i = next;
    }
    ranges.push_back({offset, CheckedCount(chunks.size())});
  }
  CopyToDevice(indices, m_body_indices);
  CopyToDevice(chunks, m_body_chunks);
  CopyToDevice(ranges, m_body_ranges);
  m_body_totals.resize(bodies.size());
  m_host_bodies.resize(bodies.size());
  m_load_partials.resize(chunks.size());
}

void ReflectedPopulationGpu::AccumulateBodyLoads(
    amrex::Geometry const& geometry, std::array<double, 3> const& moment_center,
    std::vector<double>& loads) {
  if (m_jobs.empty() || loads.empty())
    return;
  auto const* chunks = m_body_chunks.data();
  auto const* ranges = m_body_ranges.data();
  auto const* indices = m_body_indices.data();
  auto const* jobs = m_jobs.data();
  auto const* masses = m_source_masses.data();
  auto* partials = m_load_partials.data();
  auto* totals = m_body_totals.data();
  amrex::GpuArray<double, 3> const prob_lo{
      geometry.ProbLo(0), geometry.ProbLo(1), geometry.ProbLo(2)};
  amrex::GpuArray<double, 3> const cell_size{
      geometry.CellSize(0), geometry.CellSize(1), geometry.CellSize(2)};
  amrex::GpuArray<int, 3> const domain_lower{geometry.Domain().smallEnd(0),
                                             geometry.Domain().smallEnd(1),
                                             geometry.Domain().smallEnd(2)};
  amrex::GpuArray<double, 3> const center{moment_center[0], moment_center[1],
                                          moment_center[2]};

  amrex::ParallelFor(CheckedCount(m_body_chunks.size()),
                     [=] AMREX_GPU_DEVICE(int chunk) noexcept {
                       BodyLoadPartial part{};
                       for (int j = chunks[chunk].first; j < chunks[chunk].end;
                            ++j) {
                         int const i = indices[j];
                         AddImpulse(part, jobs[i], masses[i], prob_lo,
                                    cell_size, domain_lower, center);
                       }
                       partials[chunk] = part;
                     });
  amrex::ParallelFor(
      CheckedCount(m_body_ranges.size()), [=] AMREX_GPU_DEVICE(int b) noexcept {
        BodyLoadPartial sum{};
        for (int j = ranges[b].first; j < ranges[b].end; ++j)
          for (int d = 0; d < 3; ++d) {
            sum.impulse[d] += partials[j].impulse[d];
            sum.torque_impulse[d] += partials[j].torque_impulse[d];
          }
        totals[b] = sum;
      });
  amrex::Gpu::copyAsync(amrex::Gpu::deviceToHost, m_body_totals.begin(),
                        m_body_totals.end(), m_host_bodies.begin());
  amrex::Gpu::streamSynchronize();
  for (std::size_t i = 0; i < m_host_bodies.size(); ++i)
    for (int d = 0; d < 3; ++d) {
      loads[6 * i + d] += m_host_bodies[i].impulse[d];
      loads[6 * i + d + 3] += m_host_bodies[i].torque_impulse[d];
    }
}

ReflectedBodyLoad ReflectedPopulationGpu::ReduceBodyLoad(
    amrex::Geometry const& geometry,
    std::array<double, 3> const& moment_center) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_has_computed,
      "Reflected body load needs a completed source transport step.");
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
  auto const* jobs = m_jobs.data();
  auto const* source_masses = m_source_masses.data();
  auto* partials = m_load_partials.data();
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
  auto* total = m_load_total.data();
  amrex::ParallelFor(1, [=] AMREX_GPU_DEVICE(int) noexcept {
    BodyLoadPartial sum{};
    for (int chunk = 0; chunk < chunk_count; ++chunk) {
      BodyLoadPartial const& part = partials[chunk];
      for (int axis = 0; axis < 3; ++axis) {
        sum.impulse[axis] += part.impulse[axis];
        sum.torque_impulse[axis] += part.torque_impulse[axis];
      }
    }
    total[0] = sum;
  });
  amrex::Gpu::copy(amrex::Gpu::deviceToHost, m_load_total.begin(),
                   m_load_total.end(), m_host_load.begin());
  amrex::Gpu::streamSynchronizeAll();
  for (int axis = 0; axis < 3; ++axis) {
    result.impulse[axis] = m_host_load[0].impulse[axis];
    result.torque_impulse[axis] = m_host_load[0].torque_impulse[axis];
    if (!std::isfinite(result.impulse[axis]) ||
        !std::isfinite(result.torque_impulse[axis])) {
      throw std::runtime_error("Invalid reflected body load.");
    }
  }
  return result;
}

} // namespace lbm3d::ibm
