#include "ReflectedPopulationGpu.H"
#include "ReflectedLoadProbe.H"
#include "ReflectedSampleIndex.H"
#include "ReflectedTargetRoutes.H"

#include <BodyLookup.H>
#include <D3Q19.H>
#include <DeviceTable.H>

#include <AMReX_Gpu.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuReduce.H>
#include <AMReX_Math.H>

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace lbm3d::ibm {
namespace {

using CellIndex = case_io::CellIndex;
using lbm3d::detail::CopyToDevice;
constexpr int load_chunk_size = 32;
constexpr double route_closure_roundoff_ulps = 64.0;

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
    detail::ReflectedSampleIndex const& cells,
    std::optional<std::span<ReflectedTargetRoute const>> expected_routes,
    std::optional<CanonicalSources> canonical)
    : m_cell_count(cells.size()) {
  static_assert(std::is_trivially_copyable_v<SourceJob>);
  static_assert(std::is_trivially_copyable_v<GradientTerm>);
  static_assert(std::is_trivially_copyable_v<RouteFlags>);
  static_assert(sizeof(RouteFlags) == 1);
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
    neighbor_count =
        ArrayCapacity::Sum(neighbor_count, gradient.neighbors.size());
  }
  if (std::adjacent_find(gradients.begin(), gradients.end(),
                         [](auto const& a, auto const& b) {
                           return a.source_cell == b.source_cell;
                         }) != gradients.end())
    throw std::invalid_argument("Duplicate reflected population gradient.");
  std::vector<SourceJob> jobs;
  std::vector<double> hit(sources.size() * 12);
  std::vector<GradientTerm> terms;
  std::size_t path_count = 0;
  if (canonical) {
    path_count = canonical->path_count;
  } else {
    for (auto const& source : sources) {
      if (source.targets.size() >
          std::size_t(std::numeric_limits<int>::max()) - path_count)
        throw std::overflow_error(
            "Reflected path count exceeds GPU index range.");
      path_count += source.targets.size();
    }
    detail::OrderReflectedSources(sources);
  }
  CheckedCount(path_count);
  std::vector<double> volumes(path_count);
  std::array<std::vector<double>, 3> moments;
  for (auto& component : moments)
    component.resize(path_count);
  std::vector<RouteFlags> flags(path_count);
  auto const bound = ArrayCapacity::Sum(
      neighbor_count, std::min(gradients.size(), sources.size()));
  if (bound > terms.max_size())
    throw std::overflow_error("Reflected gradient workspace exceeds capacity.");
  terms.reserve(bound);
  std::size_t used_neighbors = 0;
  auto stencil = gradients.begin();
  std::size_t sample_cursor = 0;
  jobs.reserve(sources.size());
  static_assert(d3q19::ndir <= std::numeric_limits<unsigned>::digits);
  m_source_cells.reserve(std::min(gradients.size(), sources.size()));
  // Every output consumes at least one of the checked physical paths.
  int output_count = 0;
  if (!expected_routes) {
    m_route_offsets.reserve(sources.size() + 1);
    m_route_offsets.push_back(0);
  }
  std::size_t paths_planned = 0;
  constexpr std::size_t width = 32;
  static_assert(width <= std::numeric_limits<unsigned short>::max());
  static_assert(d3q19::ndir - 1 <= std::numeric_limits<unsigned short>::max());
  std::array<int, width> starts{}, strides{};
  double centroid[3]{};
  for (auto& source : sources) {
    bool const same_cell = !m_source_cells.empty() &&
                           m_source_cells.back().cell == source.source_cell;
    if (same_cell &&
        jobs.back().incoming_direction == source.incoming_direction)
      throw std::invalid_argument("Duplicate reflected population source.");
    if (same_cell && jobs.back().incoming_direction > source.incoming_direction)
      throw std::invalid_argument("Reflected source directions out of order.");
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

    job.incoming_direction =
        static_cast<unsigned short>(source.incoming_direction);
    // Within a warp, pack equal-length rows column by column, shortest
    // first. Only route addresses change. Sources and target slots retain
    // their original order, and no lanes are allocated for missing paths.
    auto const row = jobs.size();
    auto const lane = row % width;
    if (!lane) {
      std::array<std::pair<std::size_t, std::size_t>, width> lengths;
      auto const count = std::min(width, sources.size() - row);
      for (std::size_t i = 0; i < count; ++i)
        lengths[i] = {sources[row + i].targets.size(), i};
      std::sort(lengths.begin(), lengths.begin() + count);
      auto first = paths_planned;
      for (std::size_t i = 0; i < count;) {
        auto end = i + 1;
        while (end < count && lengths[end].first == lengths[i].first)
          ++end;
        for (auto j = i; j < end; ++j) {
          starts[lengths[j].second] = CheckedCount(first + (j - i));
          strides[lengths[j].second] = int(end - i);
        }
        // Reject a stale bound before writing any lane of this warp.
        first += (end - i) * lengths[i].first;
        if (first > path_count)
          throw std::invalid_argument("Excess reflected physical paths.");
        i = end;
      }
    }
    job.first_route = starts[lane];
    job.route_stride = static_cast<unsigned short>(strides[lane]);
    job.route_count = CheckedCount(source.targets.size());
    job.first_output = output_count;
    paths_planned += source.targets.size();
    job.fluid_volume = source.fluid.volume;
    // AppendEbSources expands one fluid record into all its directions.
    // Standalone sources may carry different moments at the same address.
    if (!same_cell || !canonical)
      for (int axis = 0; axis < 3; ++axis)
        centroid[axis] = source.fluid.first_moment[axis] / job.fluid_volume;

    // Store the nine fixed coefficients instead of a centroid plus six
    // symmetric moments. The translated tensor need not be symmetric.
    constexpr int symmetric[3][3]{{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
    for (int i = 0; i < 3; ++i) {
      auto const head = row + 4 * i * sources.size();
      hit[head] = source.hit.first_moment[i];
      for (int j = 0; j < 3; ++j)
        hit[head + (1 + j) * sources.size()] = std::fma(
            -centroid[j], hit[head], source.hit_second_moment[symmetric[i][j]]);
    }
    // Share the source term and its ordered neighbors across directions.
    // The two counts fit int independently, so their sum fits unsigned int.
    if (same_cell) {
      job.first_term = jobs.back().first_term;
    } else {
      m_source_cells.push_back({source.source_cell, 0});
      used_neighbors += stencil->neighbors.size();
      CheckedCount(used_neighbors);
      job.first_term = static_cast<unsigned int>(terms.size());
      // Only the distinct source centers advance monotonically. A stencil
      // can revisit arbitrary samples, including previous source centers.
      int const center =
          cells.MatchSlot(source.source_cell, sample_cursor).sample;
      terms.push_back({center < 0 ? sample_index(source.source_cell) : center,
                       static_cast<int>(stencil->neighbors.size()),
                       stencil->source_coefficient});
      for (auto const& neighbor : stencil->neighbors)
        terms.push_back({sample_index(neighbor.cell), 0, neighbor.coefficient});
    }

    job.source_cell_index = CheckedCount(m_source_cells.size() - 1);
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
          path > 0 &&
          source.targets[path - 1].target_cell == target.target_cell &&
          source.targets[path - 1].outgoing_direction ==
              target.outgoing_direction;
      if (!same_target) {
        if (expected_routes) {
          if (std::size_t(output_count) >= expected_routes->size())
            throw std::invalid_argument("Missing AA target route at output " +
                                        std::to_string(output_count));
          auto const& route = (*expected_routes)[output_count];
          if (route.source_cell != source.source_cell ||
              route.incoming_direction != source.incoming_direction ||
              route.target_cell != target.target_cell ||
              route.outgoing_direction != target.outgoing_direction)
            throw std::invalid_argument(
                "AA target route order differs at output " +
                std::to_string(output_count));
        } else {
          m_route_keys.push_back({source.source_cell, source.incoming_direction,
                                  target.target_cell,
                                  target.outgoing_direction});
        }
        ++output_count;
      } else {
        flags[slot - job.route_stride].bits &= ~RouteFlags::last_for_target;
      }
      volumes[slot] = target.moment.volume;
      flags[slot].bits = RouteFlags::last_for_target;
      if (target.outgoing_direction != source.incoming_direction)
        flags[slot].bits |= RouteFlags::reflected;
      for (int axis = 0; axis < 3; ++axis) {
        // Both limiter and mass passes use this fixed offset. Match the
        // device's fused subtraction without changing the raw wall moments.
        moments[axis][slot] = std::fma(-volumes[slot], centroid[axis],
                                       target.moment.first_moment[axis]);
      }
      routed_volume += volumes[slot];
      if (flags[slot].Reflected()) {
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
    m_source_cells.back().directions |= 1u << source.incoming_direction;
    if (!expected_routes)
      m_route_offsets.push_back(output_count);
  }
  if (paths_planned != path_count)
    throw std::invalid_argument("Missing reflected physical paths.");
  if (expected_routes && expected_routes->size() != std::size_t(output_count))
    throw std::invalid_argument("Extra AA target routes after " +
                                std::to_string(output_count) + " outputs.");
  decltype(sources)().swap(sources);
  decltype(gradients)().swap(gradients);
  // Host mirrors remain live through the final synchronous route upload.
  m_upload_host_bytes = CapacityBytes(jobs, hit, terms, volumes, flags,
                                      moments[0], moments[1], moments[2]);
  m_jobs.Upload(jobs);
  CopyToDevice(hit, m_hit);
  CopyToDevice(terms, m_terms);
  CopyToDevice(volumes, m_route_volumes);
  for (int axis = 0; axis < 3; ++axis)
    CopyToDevice(moments[axis], m_route_moments[axis]);
  CopyToDevice(flags, m_route_flags);
  m_route_masses.resize(output_count, amrex::GrowthStrategy::Exact);
  if (!m_jobs.empty())
    m_first_failure.Define();
}

std::vector<ReflectedSourceKey> ReflectedPopulationGpu::Sources() const {
  std::vector<ReflectedSourceKey> keys;
  keys.reserve(SourceCount());
  for (auto const& row : m_source_cells)
    for (auto bits = row.directions; bits; bits &= bits - 1)
      keys.push_back({row.cell, std::countr_zero(bits)});
  return keys;
}

// Decode only the failing job. No per-direction index or host copy of the
// device jobs is needed on the normal path.
ReflectedSourceKey ReflectedPopulationGpu::FailedSource(int index) const {
  for (auto const& row : m_source_cells) {
    int const count = std::popcount(row.directions);
    if (index < count) {
      auto bits = row.directions;
      for (int i = 0; i < index; ++i)
        bits &= bits - 1;
      return {row.cell, std::countr_zero(bits)};
    }
    index -= count;
  }
  throw std::logic_error("Invalid reflected source failure index.");
}

void ReflectedPopulationGpu::ReserveLoads(std::size_t body_chunks) {
  if (m_jobs.empty())
    return;
  // Per-body chunks partition the same sources and can split total chunks.
  // Either reduction overwrites its workspace before consuming the partials.
  auto const total = 1 + (m_jobs.size() - 1) / load_chunk_size;
  if (body_chunks || m_load_partials.empty())
    m_load_partials.resize(std::max(total, body_chunks),
                           amrex::GrowthStrategy::Exact);
  if (!m_load_moments.empty())
    return;
  // Jobs already hold the cell index and direction. Only coordinates
  // need a separate device table when loads are requested.
  std::vector<CellIndex> cells;
  cells.reserve(m_source_cells.size());
  for (auto const& row : m_source_cells)
    cells.push_back(row.cell);
  CopyToDevice(cells, m_load_cells);
  m_load_moments.resize(m_jobs.size(), amrex::GrowthStrategy::Exact);
  m_load_total.resize(1, amrex::GrowthStrategy::Exact);
  m_host_load.resize(1, amrex::GrowthStrategy::Exact);
}

ReflectedPopulationGpuResult const& ReflectedPopulationGpu::Compute(
    std::vector<PostCollisionCellValues> const& values,
    bool include_source_masses) {
  amrex::Gpu::DeviceVector<PostCollisionCellValues> device_values;
  CopyToDevice(values, device_values);
  Evaluate(device_values, include_source_masses ? SourceOutput::HostReference
                                                : SourceOutput::Loads);
  m_result.route_masses.resize(m_route_masses.size(),
                               amrex::GrowthStrategy::Exact);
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
  auto const* terms = m_terms.data();
  auto const* hit = m_hit.data();
  auto const pitch = m_jobs.size();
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
    m_source_masses.resize(m_jobs.size(), amrex::GrowthStrategy::Exact);
  auto* source_masses =
      include_source_masses ? m_source_masses.data() : nullptr;
  int const source_count = CheckedCount(m_jobs.size());
  auto* first_failure = m_first_failure.Reset(Failure(source_count) << 8);
  auto eval = [=] AMREX_GPU_DEVICE(SourceJob const& job,
                                   int source_index) noexcept {
    int const q = job.incoming_direction;
    auto const* row = terms + job.first_term;
    auto const& center = row[0];
    double const mean = samples[center.cell_index].populations[q];
    if (!(mean >= 0.0) || !amrex::Math::isfinite(mean)) {
      amrex::Gpu::Atomic::Min(first_failure,
                              (Failure(source_index) << 8) | 1ULL);
      return;
    }
    double slope[3];
    for (int axis = 0; axis < 3; ++axis) {
      slope[axis] = center.coefficient[axis] * mean;
    }
    for (int index = 0; index < center.neighbor_count; ++index) {
      auto const& neighbor = row[index + 1];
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
    // One source owns all its output slots. Most sources need no limiting.
    // Try unit slope first. If a path requires limiting, finish the bound
    // scan and replay this source, overwriting any earlier completed groups.
    double limiter = 1.;
    double reflected_mass, routed_mass;
    for (;;) {
      double bound = 1.;
      reflected_mass = 0.;
      routed_mass = 0.;
      double target_mass = 0.;
      int output_slot = job.first_output;
      for (int index = 0; index < job.route_count; ++index) {
        int const slot = job.first_route + index * job.route_stride;
        double correction = 0.;
        for (int axis = 0; axis < 3; ++axis)
          correction += slope[axis] * moments[axis][slot];

        // Round the base before the comparison and FMA. A ratio >= 1
        // cannot tighten the bound. No division on unlimited paths.
        double const base = volumes[slot] * mean;
        if (limiter == 1. && base < -correction) {
          double const ratio = base / -correction;
          bound = ratio < bound ? ratio : bound;
        }
        if (bound < 1.)
          continue;
        double const mass = std::fma(limiter, correction, base);
        if (!(mass >= 0.0)) {
          amrex::Gpu::Atomic::Min(first_failure,
                                  (Failure(source_index) << 8) | 2ULL);
          return;
        }
        target_mass += mass;
        if (flags[slot].LastForTarget()) {
          route_masses[output_slot++] = target_mass;
          routed_mass += target_mass;
          target_mass = 0.;
        }
        if (flags[slot].Reflected())
          reflected_mass += mass;
      }
      if (bound == 1.)
        break;
      limiter = bound > 0. ? ::nextafter(bound, 0.) : bound;
    }
    ReflectedSourceMass output;
    output.limiter = limiter;
    output.source_mass = job.fluid_volume * mean;
    output.reflected_mass = reflected_mass;
    for (int axis = 0; axis < 3; ++axis) {
      auto const head = source_index + 4 * axis * pitch;
      double first_mass_moment = hit[head] * mean;
      for (int component = 0; component < 3; ++component) {
        first_mass_moment +=
            limiter * slope[component] * hit[head + (1 + component) * pitch];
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
                             (job.route_count + 1.0) * output.source_mass;
    if (::fabs(routed_mass - output.source_mass) > tolerance) {
      amrex::Gpu::Atomic::Min(first_failure,
                              (Failure(source_index) << 8) | 5ULL);
    }
  };
  m_jobs.Submit(eval);
  if (include_source_masses) {
    m_host_source_masses.resize(m_source_masses.size(),
                                amrex::GrowthStrategy::Exact);
    amrex::Gpu::copyAsync(amrex::Gpu::deviceToHost, m_source_masses.begin(),
                          m_source_masses.end(), m_host_source_masses.begin());
  }
  auto const failure = m_first_failure.Finish();
  int const failed_source = int(failure >> 8);
  if (failed_source != source_count) {
    int const reason_code = int(failure & 0xffULL);
    char const* reason =
        reason_code <= 2   ? "Invalid postcollision population or route mass"
        : reason_code == 3 ? "Invalid reflected source hit mass"
        : reason_code == 4 ? "Invalid reflected source hit moment"
                           : "Reflected source population mass does not close";
    auto const source = FailedSource(failed_source);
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
AddImpulse(Partial& partial, ReflectedPopulationGpu::SourceJob const& job,
           CellIndex const* cells,
           lbm3d::detail::PopulationStencil const& stencil,
           ReflectedPopulationGpu::LoadMoments const& mass,
           amrex::GpuArray<double, 3> const& prob_lo,
           amrex::GpuArray<double, 3> const& cell_size,
           amrex::IntVect const& domain_lower,
           amrex::GpuArray<double, 3> const& center) noexcept {

  auto const& cell = cells[job.source_cell_index];
  int const q = job.incoming_direction;
  int const velocity[3]{stencil.cx[q], stencil.cy[q], stencil.cz[q]};
  double radius_moment[3];
  for (int axis = 0; axis < 3; ++axis) {
    double const source_lower =
        prob_lo[axis] + (cell[axis] - domain_lower[axis]) * cell_size[axis];
    radius_moment[axis] = (source_lower - center[axis]) * mass.reflected_mass +
                          mass.reflected_first_mass_moment[axis];
    partial.impulse[axis] += 2.0 * velocity[axis] * mass.reflected_mass;
  }
  partial.torque_impulse[0] +=
      2.0 * (radius_moment[1] * velocity[2] - radius_moment[2] * velocity[1]);
  partial.torque_impulse[1] +=
      2.0 * (radius_moment[2] * velocity[0] - radius_moment[0] * velocity[2]);
  partial.torque_impulse[2] +=
      2.0 * (radius_moment[0] * velocity[1] - radius_moment[1] * velocity[0]);
}

// One full block per component. The CPU follows the same FP64 addition
// tree as AMReX's warp shuffle followed by the warp leaders' reduction.
constexpr int load_threads = 256;
constexpr int load_warp = 32;
#ifdef AMREX_USE_CUDA
static_assert(load_warp == amrex::Gpu::Device::warp_size);
#else
double ReduceLoadBlock(std::array<double, load_threads>& sums) {
  for (int offset = load_warp / 2; offset; offset /= 2)
    for (int first = 0; first < load_threads; first += load_warp)
      for (int j = first; j < first + offset; ++j)
        sums[j] += sums[j + offset];
  for (int offset = load_threads / 2; offset >= load_warp; offset /= 2)
    for (int j = 0; j < offset; j += load_warp)
      sums[j] += sums[j + offset];
  return sums[0];
}
#endif

// A null range table denotes the rank-wide total. Keep the first-stage
// partials read-only: named bodies can share them with the rank total.
void ReduceLoadChunks(ReflectedPopulationGpu::BodyLoadPartial const* partials,
                      int chunk_count,
                      ReflectedPopulationGpu::LoadRange const* ranges,
                      int outputs,
                      ReflectedPopulationGpu::BodyLoadPartial* totals) {
  bool const tree = chunk_count / load_threads >= outputs;
#ifdef AMREX_USE_CUDA
  int const width = tree ? load_threads : 1;
#else
  constexpr int width = 1;
#endif
  amrex::ParallelFor<load_threads>(
      amrex::Long(outputs) * 6 * width,
      [=] AMREX_GPU_DEVICE(amrex::Long index) noexcept {
        auto const task = tree ? index / width : index;
        int const body = static_cast<int>(task / 6);
        int const component = static_cast<int>(task % 6);
        int const axis = component % 3;
        auto const range =
            ranges ? ranges[body]
                   : ReflectedPopulationGpu::LoadRange{0, chunk_count};
        int const lane = tree ? static_cast<int>(index % width) : 0;
        double sum = 0.;
#ifndef AMREX_USE_CUDA
        std::array<double, load_threads> sums{};
#else
#pragma unroll 4
#endif
        for (amrex::Long i = amrex::Long(range.first) + lane; i < range.end;
             i += width) {
          auto const& part = partials[i];
          double const x =
              component < 3 ? part.impulse[axis] : part.torque_impulse[axis];
#ifndef AMREX_USE_CUDA
          if (tree)
            sums[(i - range.first) % load_threads] += x;
          else
#endif
            sum += x;
        }
        if (tree) {
#ifdef AMREX_USE_CUDA
          sum = amrex::Gpu::blockReduceSum(sum);
          if (lane != 0)
            return;
#else
          sum = ReduceLoadBlock(sums);
#endif
        }
        auto& total = totals[body];
        (component < 3 ? total.impulse : total.torque_impulse)[axis] = sum;
      });
}
} // namespace

void ReflectedPopulationGpu::PlanBodyLoads(
    std::vector<BodyRegion> const& bodies) {
  if (bodies.empty())
    return;
  ValidateBodyRegions(bodies);
  int const count = CheckedCount(SourceCount());
  // A sole body covers the validated source sequence in exactly the same
  // order and chunk boundaries as the total. No second device plan is needed.
  if (bodies.size() == 1) {
    for (auto const& row : m_source_cells)
      if (!bodies.front().support.contains(amrex::IntVect(row.cell)))
        throw std::invalid_argument("EB2 source outside named body supports");
    ReserveLoads();
    m_planned_bodies = 1;
    return;
  }
  CheckedCount(bodies.size());
  bool ordered = true;
  std::vector<int> owners(m_source_cells.size()), cursor(bodies.size());
  {
    grid::BodyLookup lookup(bodies);
    for (std::size_t i = 0; i < m_source_cells.size(); ++i) {
      int const owner = lookup.Find(m_source_cells[i].cell);
      if (owner < 0)
        throw std::invalid_argument("EB2 source outside named body supports");
      if (i && owner < owners[i - 1])
        ordered = false;
      owners[i] = owner;
      cursor[owner] += std::popcount(m_source_cells[i].directions);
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
  // Nondecreasing body IDs make the stable scatter an identity even
  // when a body boundary splits one of the total load chunks.
  std::vector<int> indices;
  if (!ordered) {
    indices.resize(count);
    int source = 0;
    for (std::size_t i = 0; i < m_source_cells.size(); ++i) {
      int& next = cursor[owners[i]];
      for (int n = std::popcount(m_source_cells[i].directions); n; --n)
        indices[next++] = source++;
    }
  }
  std::vector<int>().swap(owners);
  // Reuse only if every chunk has the very same source sequence and
  // FP64 summation boundary as the rank total. A rank can own a subset
  // of the named bodies, including just one body or none.
  m_same_load_chunks = ordered;
  for (std::size_t c = 0; c < chunks.size() && m_same_load_chunks; ++c)
    m_same_load_chunks = chunks[c].first == c * load_chunk_size &&
                         chunks[c].end == std::min<std::size_t>(
                                              (c + 1) * load_chunk_size, count);
  if (!m_same_load_chunks) {
    CopyToDevice(indices, m_body_indices);
    m_body_chunks.Upload(chunks);
  }
  CopyToDevice(ranges, m_body_ranges);
  m_body_totals.resize(bodies.size(), amrex::GrowthStrategy::Exact);
  m_host_bodies.resize(bodies.size(), amrex::GrowthStrategy::Exact);
  ReserveLoads(chunks.size());
}

ReflectedBodyLoad ReflectedPopulationGpu::ReduceBodyLoad(
    amrex::Geometry const& geometry, std::array<double, 3> const& moment_center,
    std::span<double> loads) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_loads_valid, "Reflected body load needs this step's source masses.");
  AMREX_ALWAYS_ASSERT(loads.empty() || loads.size() == 6 * m_planned_bodies);
#if LBM_ENABLE_TEST_HOOKS
  if (test::reflected_load_probe)
    test::reflected_load_probe(geometry, Sources(), m_load_moments);
#endif
  ReflectedBodyLoad result;
  if (m_jobs.empty()) {
    return result;
  }
  auto const prob_lo = geometry.ProbLoArray();
  auto const cell_size = geometry.CellSizeArray();
  auto const domain_lower = geometry.Domain().smallEnd();
  amrex::GpuArray<double, 3> const center{moment_center[0], moment_center[1],
                                          moment_center[2]};
  auto const* jobs = m_jobs.data();
  auto const* cells = m_load_cells.data();
  static auto const lattice = lbm3d::detail::MakePopulationStencil();
  auto const stencil = lattice;
  auto const* source_masses = m_load_moments.data();
  auto* partials = m_load_partials.data();
  int const source_count = CheckedCount(m_jobs.size());
  int const chunk_count = 1 + (source_count - 1) / load_chunk_size;
  bool const bodies = !loads.empty() && m_planned_bodies > 1;
  // For distinct source sequences reduce body chunks before reusing
  // their storage for the rank total. Identical chunks need one pass.
  if (bodies && !m_same_load_chunks) {
    auto const* indices =
        m_body_indices.empty() ? nullptr : m_body_indices.data();
    m_body_chunks.Submit(
        [=] AMREX_GPU_DEVICE(LoadRange const& range, int chunk) noexcept {
          BodyLoadPartial part{};
          for (int j = range.first; j < range.end; ++j) {
            int const i = indices ? indices[j] : j;
            AddImpulse(part, jobs[i], cells, stencil, source_masses[i], prob_lo,
                       cell_size, domain_lower, center);
          }
          partials[chunk] = part;
        });
  }
  auto reduce_bodies = [&] {
    ReduceLoadChunks(partials, CheckedCount(m_load_partials.size()),
                     m_body_ranges.data(), CheckedCount(m_body_ranges.size()),
                     m_body_totals.data());
    amrex::Gpu::copyAsync(amrex::Gpu::deviceToHost, m_body_totals.begin(),
                          m_body_totals.end(), m_host_bodies.begin());
  };
  if (bodies && !m_same_load_chunks)
    reduce_bodies();
  amrex::ParallelFor(chunk_count, [=] AMREX_GPU_DEVICE(int chunk) noexcept {
    BodyLoadPartial partial{};
    int const first = chunk * load_chunk_size;
    int const end = source_count - first > load_chunk_size
                        ? first + load_chunk_size
                        : source_count;
    for (int index = first; index < end; ++index) {
      AddImpulse(partial, jobs[index], cells, stencil, source_masses[index],
                 prob_lo, cell_size, domain_lower, center);
    }
    partials[chunk] = partial;
  });
  if (bodies && m_same_load_chunks)
    reduce_bodies();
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
