#include "ReflectedTransportFragments.H"
#include "GpuReflectedMoments.H"

#include <D3Q19.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace lbm3d::preprocess {
namespace {

using SurfelKey = std::pair<std::uint64_t, CellIndex>;
constexpr double target_partition_relative_tolerance = 1.0e-10;

std::string CellLabel(CellIndex const& cell) {
  return std::to_string(cell[0]) + "," + std::to_string(cell[1]) + "," +
         std::to_string(cell[2]);
}

VoxelBox CellBox(CellIndex const& cell, Point3 const& domain_lower,
                 Point3 const& cell_size) {
  VoxelBox box;
  for (int d = 0; d < 3; ++d) {
    box.lower[d] = domain_lower[d] + cell[d] * cell_size[d];
    box.upper[d] = box.lower[d] + cell_size[d];
  }
  return box;
}

case_io::TransportMoment LocalMoment(VolumeMoment const& moment,
                                     Point3 const& source_lower) {
  case_io::TransportMoment local;
  local.volume = moment.volume;
  for (int d = 0; d < 3; ++d) {
    local.first_moment[d] =
        moment.volume * (moment.centroid[d] - source_lower[d]);
  }
  return local;
}

void Add(case_io::TransportMoment& sum, case_io::TransportMoment const& part) {
  sum.volume += part.volume;
  for (int d = 0; d < 3; ++d) {
    sum.first_moment[d] += part.first_moment[d];
  }
}

void CheckPartition(case_io::TransportMoment const& parts,
                    case_io::TransportMoment const& support,
                    Point3 const& cell_size, CellIndex const& source, int q,
                    std::uint64_t triangle_id, char const* stage,
                    double relative_tolerance, double voxel_roundoff_cells) {
  double const cell_volume = cell_size[0] * cell_size[1] * cell_size[2];
  // Independently clipped target polyhedra have a voxel-scale roundoff
  // floor even when their swept support occupies a tiny part of the voxel.
  double const tolerance =
      std::max(relative_tolerance * support.volume,
               voxel_roundoff_cells * std::numeric_limits<double>::epsilon() *
                   cell_volume);
  if (std::abs(parts.volume - support.volume) > tolerance) {
    std::ostringstream message;
    message.precision(17);
    message << "Reflected transport " << stage
            << " volume mismatch source=" << CellLabel(source) << " q=" << q
            << " triangle=" << triangle_id << " parts=" << parts.volume
            << " support=" << support.volume
            << " relative=" << (parts.volume - support.volume) / support.volume;
    throw std::runtime_error(message.str());
  }
  for (int d = 0; d < 3; ++d) {
    if (std::abs(parts.first_moment[d] - support.first_moment[d]) >
        tolerance * cell_size[d]) {
      std::ostringstream message;
      message.precision(17);
      message << "Reflected transport " << stage
              << " first-moment mismatch source=" << CellLabel(source)
              << " q=" << q << " triangle=" << triangle_id << " axis=" << d
              << " parts=" << parts.first_moment[d]
              << " support=" << support.first_moment[d];
      throw std::runtime_error(message.str());
    }
  }
}

std::vector<ClippedSurfel const*>
MatchFacets(std::vector<SurfelRecord> const& surfels,
            std::vector<DirectionalSurfel> const& directions) {
  std::map<SurfelKey, ClippedSurfel const*> facets;
  for (SurfelRecord const& surfel : surfels) {
    if (!facets
             .emplace(SurfelKey{surfel.triangle_id, surfel.cell},
                      &surfel.geometry)
             .second) {
      throw std::invalid_argument("Duplicate clipped Surfel identity.");
    }
  }
  std::vector<ClippedSurfel const*> direction_facets;
  direction_facets.reserve(directions.size());
  for (DirectionalSurfel const& direction : directions) {
    if (direction.incoming_direction <= 0 ||
        direction.incoming_direction >= d3q19::ndir) {
      throw std::invalid_argument("Invalid incoming Surfel direction.");
    }
    auto const facet =
        facets.find(SurfelKey{direction.triangle_id, direction.surfel_cell});
    if (facet == facets.end()) {
      throw std::invalid_argument(
          "Directional Surfel lacks its clipped facet.");
    }
    direction_facets.push_back(facet->second);
  }
  return direction_facets;
}

} // namespace

std::vector<case_io::TransportSourceFragment> BuildFragments(
    int producer_box_id, std::vector<SurfelRecord> const& surfels,
    std::vector<DirectionalSurfel> const& directions,
    Point3 const& domain_lower, Point3 const& cell_size,
    FluidCellMoment const& fluid_moment, ValidGridCell const& valid_cell,
    std::uint64_t* roundoff_supports,
    std::vector<GpuReflectedMomentResult> const* gpu_results,
    std::uint64_t* swept_cpu_fallbacks, std::uint64_t* target_cpu_fallbacks) {
  if (producer_box_id < 0 || !fluid_moment || !valid_cell) {
    throw std::invalid_argument(
        "Reflected transport fragments need a box and fluid geometry.");
  }
  double cell_volume = 1.0;
  for (int d = 0; d < 3; ++d) {
    if (!std::isfinite(cell_size[d]) || cell_size[d] <= 0.0 ||
        !std::isfinite(domain_lower[d])) {
      throw std::invalid_argument("Reflected transport needs finite cells.");
    }
    cell_volume *= cell_size[d];
  }
  double const geometric_zero = 64.0 * std::numeric_limits<double>::epsilon() *
                                std::numeric_limits<double>::epsilon() *
                                cell_volume;
  auto const direction_facets = MatchFacets(surfels, directions);
  bool const gpu_geometry = gpu_results != nullptr;
  std::vector<case_io::TransportSourceFragment> fragments;
  std::size_t job_index = 0;
  for (std::size_t index = 0; index < directions.size(); ++index) {
    DirectionalSurfel const& direction = directions[index];
    ClippedSurfel const& facet = *direction_facets[index];
    int const q = direction.incoming_direction;
    Point3 const sweep{-d3q19::cx[q] * cell_size[0],
                       -d3q19::cy[q] * cell_size[1],
                       -d3q19::cz[q] * cell_size[2]};
    for (SurfelOverlap const& overlap : direction.supports) {
      GpuReflectedMomentResult const* gpu_result =
          gpu_geometry ? &(*gpu_results)[job_index++] : nullptr;
      CellIndex const source = overlap.source_cell;
      VoxelBox const source_box = CellBox(source, domain_lower, cell_size);
      case_io::TransportMoment const expected =
          LocalMoment(overlap.moment, source_box.lower);
      bool const full_cpu = gpu_result == nullptr || gpu_result->needs_cpu != 0;
      bool cpu_swept = full_cpu;
      bool cpu_targets = full_cpu;
      if (!full_cpu) {
        double const threshold =
            256.0 * std::numeric_limits<double>::epsilon() * cell_volume;
        cpu_swept = gpu_result->swept_volume <= threshold;
        for (double const volume : gpu_result->target_volume) {
          cpu_targets = cpu_targets || (volume > 0.0 && volume <= threshold);
        }
      }
      if (!full_cpu) {
        double const swept_tolerance =
            4096.0 * std::numeric_limits<double>::epsilon() * expected.volume;
        double const target_tolerance = std::max(
            target_partition_relative_tolerance * expected.volume,
            16.0 * std::numeric_limits<double>::epsilon() * cell_volume);
        double target_volume = 0.0;
        Point3 target_first{};
        for (int target = 0; target < 9; ++target) {
          double const volume = gpu_result->target_volume[target];
          if (volume <= 0.0) {
            continue;
          }
          target_volume += volume;
          for (int d = 0; d < 3; ++d) {
            target_first[d] +=
                volume *
                (gpu_result->target_centroid[target][d] - source_box.lower[d]);
          }
        }
        cpu_swept = cpu_swept || std::abs(gpu_result->swept_volume -
                                          expected.volume) > swept_tolerance;
        cpu_targets = cpu_targets || std::abs(target_volume - expected.volume) >
                                         target_tolerance;
        for (int d = 0; d < 3; ++d) {
          cpu_swept = cpu_swept || std::abs(gpu_result->swept_first[d] -
                                            expected.first_moment[d]) >
                                       swept_tolerance * cell_size[d];
          cpu_targets = cpu_targets ||
                        std::abs(target_first[d] - expected.first_moment[d]) >
                            target_tolerance * cell_size[d];
        }
      }
      if (gpu_geometry && cpu_swept && swept_cpu_fallbacks != nullptr) {
        ++*swept_cpu_fallbacks;
      }
      if (gpu_geometry && cpu_targets && target_cpu_fallbacks != nullptr) {
        ++*target_cpu_fallbacks;
      }
      SweptVolumeMoments swept;
      if (cpu_swept) {
        swept = SweptSurfelVoxelMoments(facet, sweep, source_box);
      } else {
        swept.volume = gpu_result->swept_volume;
        for (int d = 0; d < 3; ++d) {
          swept.first_moment[d] = gpu_result->swept_first[d];
        }
        swept.central_second_moment = {
            gpu_result->swept_second[0], gpu_result->swept_second[1],
            gpu_result->swept_second[2], gpu_result->swept_second[3],
            gpu_result->swept_second[4], gpu_result->swept_second[5]};
      }
      case_io::TransportMoment const swept_moment{swept.volume,
                                                  swept.first_moment};
      if (expected.volume <= geometric_zero &&
          swept_moment.volume <= geometric_zero) {
        if (roundoff_supports != nullptr) {
          ++*roundoff_supports;
        }
        continue;
      }
      if (!valid_cell(source)) {
        throw std::runtime_error("Surfel support " + CellLabel(source) +
                                 " leaves finest-level valid cells.");
      }
      VolumeMoment const fluid = fluid_moment(source);
      if (!std::isfinite(fluid.volume) || fluid.volume <= 0.0) {
        throw std::runtime_error(
            "Positive Surfel support in zero-fluid cell " + CellLabel(source) +
            "; align the thin-cell fluid classifier before V13 writing.");
      }
      CheckPartition(swept_moment, expected, cell_size, source, q,
                     direction.triangle_id, "swept",
                     4096.0 * std::numeric_limits<double>::epsilon(), 0.0);
      CellIndex const direct_target{source[0] + d3q19::cx[q],
                                    source[1] + d3q19::cy[q],
                                    source[2] + d3q19::cz[q]};
      case_io::TransportSourceFragment fragment{
          producer_box_id,
          source,
          q,
          direct_target,
          LocalMoment(fluid, source_box.lower),
          {},
          {{direction.triangle_id,
            direction.surfel_cell,
            {swept.central_second_moment.xx, swept.central_second_moment.xy,
             swept.central_second_moment.xz, swept.central_second_moment.yy,
             swept.central_second_moment.yz, swept.central_second_moment.zz}}}};
      case_io::TransportMoment partition;
      int target_index = 0;
      for (int dz = d3q19::cz[q] == 0 ? 0 : -1;
           dz <= (d3q19::cz[q] == 0 ? 0 : 1); ++dz) {
        for (int dy = d3q19::cy[q] == 0 ? 0 : -1;
             dy <= (d3q19::cy[q] == 0 ? 0 : 1); ++dy) {
          for (int dx = d3q19::cx[q] == 0 ? 0 : -1;
               dx <= (d3q19::cx[q] == 0 ? 0 : 1); ++dx) {
            CellIndex const target{source[0] + dx, source[1] + dy,
                                   source[2] + dz};
            VolumeMoment moment;
            if (cpu_targets) {
              moment = ReflectedSurfelVoxelMoment(
                  facet, sweep, source_box,
                  CellBox(target, domain_lower, cell_size));
            } else {
              moment.volume = gpu_result->target_volume[target_index];
              for (int d = 0; d < 3; ++d) {
                moment.centroid[d] =
                    gpu_result->target_centroid[target_index][d];
              }
            }
            ++target_index;
            if (moment.volume <= 0.0) {
              continue;
            }
            CellIndex const predecessor{target[0] + d3q19::cx[q],
                                        target[1] + d3q19::cy[q],
                                        target[2] + d3q19::cz[q]};
            if (!valid_cell(target) || !valid_cell(predecessor)) {
              throw std::runtime_error(
                  "Reflected target or predecessor leaves the finest grid.");
            }
            if (fluid_moment(target).volume <= 0.0) {
              throw std::runtime_error(
                  "Positive reflected route enters zero-fluid target " +
                  CellLabel(target) +
                  "; align the thin-cell classifier before V13 writing.");
            }
            case_io::TransportMoment const local =
                LocalMoment(moment, source_box.lower);
            Add(partition, local);
            fragment.reflected.push_back(
                {direction.triangle_id, direction.surfel_cell, target, local});
          }
        }
      }
      CheckPartition(partition, expected, cell_size, source, q,
                     direction.triangle_id, "target partition",
                     target_partition_relative_tolerance, 16.0);
      fragments.push_back(std::move(fragment));
    }
  }
  std::sort(fragments.begin(), fragments.end(),
            [](auto const& left, auto const& right) {
              return std::tie(left.source_cell, left.incoming_direction,
                              left.supports.front().triangle_id,
                              left.supports.front().surfel_cell) <
                     std::tie(right.source_cell, right.incoming_direction,
                              right.supports.front().triangle_id,
                              right.supports.front().surfel_cell);
            });
  return fragments;
}

std::vector<GpuReflectedMomentJob>
BuildGpuReflectedMomentJobs(std::vector<SurfelRecord> const& surfels,
                            std::vector<DirectionalSurfel> const& directions,
                            Point3 const& domain_lower,
                            Point3 const& cell_size) {
  auto const direction_facets = MatchFacets(surfels, directions);
  std::vector<GpuReflectedMomentJob> jobs;
  for (std::size_t index = 0; index < directions.size(); ++index) {
    DirectionalSurfel const& direction = directions[index];
    ClippedSurfel const& surfel = *direction_facets[index];
    for (SurfelOverlap const& overlap : direction.supports) {
      GpuReflectedMomentJob job;
      job.vertex_count = static_cast<int>(surfel.vertices.size());
      for (int p = 0; p < std::min(job.vertex_count, 9); ++p) {
        for (int d = 0; d < 3; ++d) {
          job.vertices[p][d] = surfel.vertices[p][d];
        }
      }
      for (int d = 0; d < 3; ++d) {
        job.centroid[d] = surfel.centroid[d];
        job.normal[d] = surfel.normal[d];
        job.source_lower[d] =
            domain_lower[d] + overlap.source_cell[d] * cell_size[d];
        job.cell_size[d] = cell_size[d];
      }
      job.direction[0] = d3q19::cx[direction.incoming_direction];
      job.direction[1] = d3q19::cy[direction.incoming_direction];
      job.direction[2] = d3q19::cz[direction.incoming_direction];
      jobs.push_back(job);
    }
  }
  return jobs;
}

std::vector<case_io::TransportSourceFragment> BuildReflectedTransportFragments(
    int producer_box_id, std::vector<SurfelRecord> const& surfels,
    std::vector<DirectionalSurfel> const& directions,
    Point3 const& domain_lower, Point3 const& cell_size,
    FluidCellMoment const& fluid_moment, ValidGridCell const& valid_cell,
    std::uint64_t* roundoff_supports) {
  return BuildFragments(producer_box_id, surfels, directions, domain_lower,
                        cell_size, fluid_moment, valid_cell, roundoff_supports,
                        nullptr, nullptr, nullptr);
}

std::vector<case_io::TransportSourceFragment>
BuildGpuReflectedTransportFragments(
    int producer_box_id, std::vector<SurfelRecord> const& surfels,
    std::vector<DirectionalSurfel> const& directions,
    Point3 const& domain_lower, Point3 const& cell_size,
    FluidCellMoment const& fluid_moment, ValidGridCell const& valid_cell,
    std::vector<GpuReflectedMomentResult> const& gpu_results,
    std::uint64_t* roundoff_supports, std::uint64_t* swept_cpu_fallbacks,
    std::uint64_t* target_cpu_fallbacks) {
  std::size_t expected_results = 0;
  for (DirectionalSurfel const& direction : directions) {
    expected_results += direction.supports.size();
  }
  if (gpu_results.size() != expected_results) {
    throw std::invalid_argument("GPU reflected moments do not match supports.");
  }
  return BuildFragments(producer_box_id, surfels, directions, domain_lower,
                        cell_size, fluid_moment, valid_cell, roundoff_supports,
                        &gpu_results, swept_cpu_fallbacks,
                        target_cpu_fallbacks);
}

} // namespace lbm3d::preprocess
