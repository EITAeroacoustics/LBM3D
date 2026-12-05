#include "ReflectedTargetReference.H"

#include <D3Q19.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace lbm3d::preprocess {
namespace {

using SurfelKey = std::pair<std::uint64_t, CellIndex>;
using SourceKey = std::pair<CellIndex, int>;

VoxelBox CellBox(CellIndex const& cell, Point3 const& domain_lower,
                 Point3 const& cell_size) {
  VoxelBox box;
  for (int d = 0; d < 3; ++d) {
    box.lower[d] = domain_lower[d] + cell[d] * cell_size[d];
    box.upper[d] = box.lower[d] + cell_size[d];
  }
  return box;
}

SourceVolumeMoment LocalMoment(VolumeMoment const& moment,
                               Point3 const& source_lower) {
  SourceVolumeMoment local;
  local.volume = moment.volume;
  for (int d = 0; d < 3; ++d) {
    local.first_moment[d] =
        moment.volume * (moment.centroid[d] - source_lower[d]);
  }
  return local;
}

void Accumulate(SourceVolumeMoment& total, SourceVolumeMoment const& part) {
  total.volume += part.volume;
  for (int d = 0; d < 3; ++d) {
    total.first_moment[d] += part.first_moment[d];
  }
}

void CheckPartition(SourceVolumeMoment const& parts,
                    SourceVolumeMoment const& whole, double cell_volume,
                    double maximum_width) {
  double const tolerance = 1.0e-13 * cell_volume + 1.0e-10 * whole.volume;
  if (std::abs(parts.volume - whole.volume) > tolerance) {
    throw std::runtime_error("Reflected target volumes do not partition the "
                             "swept Surfel support.");
  }
  for (int d = 0; d < 3; ++d) {
    if (std::abs(parts.first_moment[d] - whole.first_moment[d]) >
        tolerance * maximum_width) {
      throw std::runtime_error("Reflected target first moments do not "
                               "partition the swept Surfel support.");
    }
  }
}

} // namespace

std::vector<ReflectedSourcePlan>
BuildReflectedTargetPlan(std::vector<SurfelRecord> const& surfels,
                         std::vector<DirectionalSurfel> const& directions,
                         Point3 const& domain_lower, Point3 const& cell_size,
                         FluidCellMoment const& fluid_moment,
                         ValidGridCell const& valid_cell) {
  if (!fluid_moment || !valid_cell) {
    throw std::invalid_argument(
        "Reflected target plan needs fluid moments and finest-grid coverage.");
  }
  double cell_volume = 1.0;
  double maximum_width = 0.0;
  for (int d = 0; d < 3; ++d) {
    if (!std::isfinite(cell_size[d]) || cell_size[d] <= 0.0 ||
        !std::isfinite(domain_lower[d])) {
      throw std::invalid_argument("Reflected target plan needs finite cells.");
    }
    cell_volume *= cell_size[d];
    maximum_width = std::max(maximum_width, cell_size[d]);
  }
  std::map<SurfelKey, ClippedSurfel const*> facets;
  for (SurfelRecord const& surfel : surfels) {
    if (!facets
             .emplace(SurfelKey{surfel.triangle_id, surfel.cell},
                      &surfel.geometry)
             .second) {
      throw std::invalid_argument("Reflected target plan has duplicate "
                                  "clipped Surfel identities.");
    }
  }
  std::map<CellIndex, VolumeMoment> fluid_cache;
  auto fluid_at = [&](CellIndex const& cell) -> VolumeMoment const& {
    auto found = fluid_cache.find(cell);
    if (found == fluid_cache.end()) {
      VolumeMoment moment = fluid_moment(cell);
      if (!std::isfinite(moment.volume) || moment.volume < 0.0 ||
          moment.volume > cell_volume * (1.0 + 1.0e-10)) {
        throw std::invalid_argument("Invalid fluid volume in reflected "
                                    "target plan.");
      }
      VoxelBox const box = CellBox(cell, domain_lower, cell_size);
      for (int d = 0; d < 3; ++d) {
        double const coordinate_tolerance =
            32.0 * std::numeric_limits<double>::epsilon() *
            std::max({1.0, std::abs(box.lower[d]), std::abs(box.upper[d])});
        if (!std::isfinite(moment.centroid[d]) ||
            (moment.volume > 0.0 &&
             (moment.centroid[d] < box.lower[d] - coordinate_tolerance ||
              moment.centroid[d] > box.upper[d] + coordinate_tolerance))) {
          throw std::invalid_argument("Invalid fluid centroid in reflected "
                                      "target plan.");
        }
      }
      found = fluid_cache.emplace(cell, moment).first;
    }
    return found->second;
  };

  std::map<SourceKey, ReflectedSourcePlan> by_source;
  for (DirectionalSurfel const& direction : directions) {
    int const q = direction.incoming_direction;
    if (q <= 0 || q >= d3q19::ndir) {
      throw std::invalid_argument("Invalid incoming Surfel direction.");
    }
    auto const found =
        facets.find(SurfelKey{direction.triangle_id, direction.surfel_cell});
    if (found == facets.end()) {
      throw std::invalid_argument("Directional Surfel lacks its clipped "
                                  "source facet.");
    }
    ClippedSurfel const& surfel = *found->second;
    Point3 const sweep{-d3q19::cx[q] * cell_size[0],
                       -d3q19::cy[q] * cell_size[1],
                       -d3q19::cz[q] * cell_size[2]};
    for (SurfelOverlap const& support : direction.supports) {
      CellIndex const source = support.source_cell;
      if (!valid_cell(source) || fluid_at(source).volume <= 0.0) {
        throw std::runtime_error("Surfel source is not a finest-level "
                                 "fluid cell.");
      }
      VoxelBox const source_box = CellBox(source, domain_lower, cell_size);
      CellIndex const direct_target{source[0] + d3q19::cx[q],
                                    source[1] + d3q19::cy[q],
                                    source[2] + d3q19::cz[q]};
      auto [entry, inserted] = by_source.try_emplace(
          SourceKey{source, q},
          ReflectedSourcePlan{source,
                              q,
                              direct_target,
                              LocalMoment(fluid_at(source), source_box.lower),
                              {},
                              {}});
      (void)inserted;
      SourceVolumeMoment partition;
      for (int dz = d3q19::cz[q] == 0 ? 0 : -1;
           dz <= (d3q19::cz[q] == 0 ? 0 : 1); ++dz) {
        for (int dy = d3q19::cy[q] == 0 ? 0 : -1;
             dy <= (d3q19::cy[q] == 0 ? 0 : 1); ++dy) {
          for (int dx = d3q19::cx[q] == 0 ? 0 : -1;
               dx <= (d3q19::cx[q] == 0 ? 0 : 1); ++dx) {
            CellIndex const target{source[0] + dx, source[1] + dy,
                                   source[2] + dz};
            VolumeMoment const moment = ReflectedSurfelVoxelMoment(
                surfel, sweep, source_box,
                CellBox(target, domain_lower, cell_size));
            if (moment.volume <= 0.0) {
              continue;
            }
            CellIndex const predecessor{target[0] + d3q19::cx[q],
                                        target[1] + d3q19::cy[q],
                                        target[2] + d3q19::cz[q]};
            if (!valid_cell(target)) {
              throw std::runtime_error(
                  "Reflected target leaves the finest valid grid.");
            }
            if (!valid_cell(predecessor)) {
              throw std::runtime_error(
                  "Reflected target predecessor leaves the finest valid grid.");
            }
            if (fluid_at(target).volume <= 0.0) {
              throw std::runtime_error("Reflected target has no fluid volume.");
            }
            SourceVolumeMoment const local =
                LocalMoment(moment, source_box.lower);
            Accumulate(partition, local);
            entry->second.reflected.push_back(
                {direction.triangle_id, direction.surfel_cell, target, local});
          }
        }
      }
      CheckPartition(partition, LocalMoment(support.moment, source_box.lower),
                     cell_volume, maximum_width);
    }
  }

  std::vector<ReflectedSourcePlan> plan;
  plan.reserve(by_source.size());
  for (auto& [key, source] : by_source) {
    (void)key;
    std::sort(source.reflected.begin(), source.reflected.end(),
              [](ReflectedTargetRoute const& a, ReflectedTargetRoute const& b) {
                return std::tie(a.triangle_id, a.surfel_cell, a.target_cell) <
                       std::tie(b.triangle_id, b.surfel_cell, b.target_cell);
              });
    SourceVolumeMoment reflected;
    for (ReflectedTargetRoute const& route : source.reflected) {
      Accumulate(reflected, route.source_moment);
    }
    source.direct.volume = source.fluid.volume - reflected.volume;
    for (int d = 0; d < 3; ++d) {
      source.direct.first_moment[d] =
          source.fluid.first_moment[d] - reflected.first_moment[d];
    }
    bool const direct_target_valid = valid_cell(source.direct_target_cell);
    double const target_fluid =
        direct_target_valid ? fluid_at(source.direct_target_cell).volume : 0.0;
    double const roundoff = 16.0 * std::numeric_limits<double>::epsilon() *
                            (source.reflected.size() + 1) * cell_volume;
    auto largest = std::max_element(
        source.reflected.begin(), source.reflected.end(),
        [](ReflectedTargetRoute const& a, ReflectedTargetRoute const& b) {
          return a.source_moment.volume < b.source_moment.volume;
        });
    bool direct_centroid_outside = false;
    if (source.direct.volume > 0.0) {
      for (int d = 0; d < 3; ++d) {
        direct_centroid_outside |=
            source.direct.first_moment[d] < 0.0 ||
            source.direct.first_moment[d] > source.direct.volume * cell_size[d];
      }
    }
    if (direct_centroid_outside && source.direct.volume > roundoff) {
      Point3 bounded_first_moment;
      for (int d = 0; d < 3; ++d) {
        bounded_first_moment[d] =
            std::clamp(source.direct.first_moment[d], 0.0,
                       source.direct.volume * cell_size[d]);
        if (std::abs(source.direct.first_moment[d] - bounded_first_moment[d]) >
            roundoff * maximum_width) {
          throw std::runtime_error(
              "Direct first moment leaves the source voxel.");
        }
      }
      if (largest == source.reflected.end()) {
        throw std::runtime_error("Surfel source has no reflected route.");
      }
      for (int d = 0; d < 3; ++d) {
        largest->source_moment.first_moment[d] +=
            source.direct.first_moment[d] - bounded_first_moment[d];
        source.direct.first_moment[d] = bounded_first_moment[d];
      }
      direct_centroid_outside = false;
    }
    if (source.direct.volume <= 0.0 || target_fluid == 0.0 ||
        direct_centroid_outside) {
      bool small_residual = std::abs(source.direct.volume) <= roundoff;
      for (int d = 0; d < 3; ++d) {
        small_residual =
            small_residual &&
            std::abs(source.direct.first_moment[d]) <= roundoff * maximum_width;
      }
      if (!small_residual) {
        if (source.direct.volume > 0.0 && !direct_target_valid) {
          throw std::runtime_error(
              "Direct target leaves the finest valid grid.");
        }
        throw std::runtime_error(
            "Direct or reflected geometry disagrees with fluid volume for " +
            std::to_string(source.source_cell[0]) + "," +
            std::to_string(source.source_cell[1]) + "," +
            std::to_string(source.source_cell[2]) +
            " q=" + std::to_string(source.incoming_direction));
      }
      if (largest == source.reflected.end()) {
        throw std::runtime_error("Surfel source has no reflected route.");
      }
      if (largest->source_moment.volume + source.direct.volume <= 0.0) {
        throw std::runtime_error("Reflected roundoff route has no volume.");
      }
      Accumulate(largest->source_moment, source.direct);
      source.direct = {};
    }
    plan.push_back(std::move(source));
  }
  return plan;
}

} // namespace lbm3d::preprocess
