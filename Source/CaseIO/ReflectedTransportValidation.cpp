#include "ReflectedTransportPackagePrivate.H"

#include <D3Q19.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace lbm3d::case_io::detail {

constexpr double moment_bound_roundoff_ulps = 64.0;
using TargetKey = std::pair<CellIndex, int>;

void Add(TransportMoment& total, TransportMoment const& part) {
  total.volume += part.volume;
  for (int d = 0; d < 3; ++d) {
    total.first_moment[d] += part.first_moment[d];
  }
}

double CellVolume(Point3 const& cell_size) {
  double volume = 1.0;
  for (double const width : cell_size) {
    if (!std::isfinite(width) || width <= 0.0) {
      throw std::invalid_argument("Invalid reflected transport cell width.");
    }
    volume *= width;
  }
  return volume;
}

void CheckMoment(TransportMoment const& moment, Point3 const& cell_size,
                 double cell_volume) {
  if (!std::isfinite(moment.volume) || moment.volume < 0.0 ||
      moment.volume >
          cell_volume * (1.0 + moment_bound_roundoff_ulps *
                                   std::numeric_limits<double>::epsilon())) {
    std::ostringstream message;
    message.precision(17);
    message << "Invalid reflected transport volume: volume=" << moment.volume
            << " cell_volume=" << cell_volume;
    throw std::invalid_argument(message.str());
  }
  for (int d = 0; d < 3; ++d) {
    double const first = moment.first_moment[d];
    double const tolerance = moment_bound_roundoff_ulps *
                             std::numeric_limits<double>::epsilon() *
                             moment.volume * cell_size[d];
    if (!std::isfinite(first) || first < -tolerance ||
        first > moment.volume * cell_size[d] + tolerance) {
      std::ostringstream message;
      message.precision(17);
      message << "Invalid source-relative first moment: axis=" << d
              << " volume=" << moment.volume << " first=" << first
              << " maximum=" << moment.volume * cell_size[d]
              << " tolerance=" << tolerance;
      throw std::invalid_argument(message.str());
    }
  }
}

CellIndex DirectTarget(CellIndex const& source, int q) {
  return {source[0] + d3q19::cx[q], source[1] + d3q19::cy[q],
          source[2] + d3q19::cz[q]};
}

bool ReflectedTargetInReach(CellIndex const& source, int q,
                            CellIndex const& target) {
  std::array<int, 3> const velocity{d3q19::cx[q], d3q19::cy[q], d3q19::cz[q]};
  for (int d = 0; d < 3; ++d) {
    int const offset = target[d] - source[d];
    if ((velocity[d] == 0 && offset != 0) ||
        (velocity[d] != 0 && (offset < -1 || offset > 1))) {
      return false;
    }
  }
  return true;
}

void CheckSource(TransportSourceData const& source, Point3 const& cell_size) {
  if (source.incoming_direction <= 0 ||
      source.incoming_direction >= d3q19::ndir || source.targets.empty()) {
    throw std::invalid_argument("Invalid reflected transport source.");
  }
  double const cell_volume = CellVolume(cell_size);
  CheckMoment(source.fluid, cell_size, cell_volume);
  CheckMoment(source.hit, cell_size, cell_volume);
  if (source.fluid.volume <= 0.0 || source.hit.volume <= 0.0) {
    throw std::invalid_argument("Reflected transport source has no fluid hit.");
  }
  for (double const value : source.hit_second_moment) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument("Invalid reflected hit second moment.");
    }
  }
  TransportMoment sum;
  TransportMoment reflected;
  int direct_count = 0;
  TargetKey previous;
  bool has_previous = false;
  int const q = source.incoming_direction;
  int const opposite = d3q19::opposite[q];
  for (TransportTargetData const& target : source.targets) {
    CheckMoment(target.moment, cell_size, cell_volume);
    if (target.moment.volume <= 0.0) {
      throw std::invalid_argument("Empty reflected transport target.");
    }
    TargetKey const key{target.target_cell, target.outgoing_direction};
    if (has_previous && !(previous < key)) {
      throw std::invalid_argument("Duplicate or unsorted transport target.");
    }
    previous = key;
    has_previous = true;
    if (target.outgoing_direction == q) {
      if (target.target_cell != DirectTarget(source.source_cell, q)) {
        throw std::invalid_argument("Invalid direct transport target.");
      }
      ++direct_count;
    } else if (target.outgoing_direction == opposite &&
               ReflectedTargetInReach(source.source_cell, q,
                                      target.target_cell)) {
      Add(reflected, target.moment);
    } else {
      throw std::invalid_argument("Invalid reflected transport target.");
    }
    Add(sum, target.moment);
  }
  if (direct_count > 1) {
    throw std::invalid_argument("Duplicate direct transport target.");
  }
  double const fluid_tolerance =
      moment_bound_roundoff_ulps * std::numeric_limits<double>::epsilon() *
      (source.targets.size() + 1) * source.fluid.volume;
  double const hit_tolerance = moment_bound_roundoff_ulps *
                               std::numeric_limits<double>::epsilon() *
                               (source.targets.size() + 1) * source.hit.volume;
  if (std::abs(sum.volume - source.fluid.volume) > fluid_tolerance ||
      std::abs(reflected.volume - source.hit.volume) > hit_tolerance) {
    throw std::invalid_argument("Reflected transport volume does not close.");
  }
  for (int d = 0; d < 3; ++d) {
    if (std::abs(sum.first_moment[d] - source.fluid.first_moment[d]) >
            fluid_tolerance * cell_size[d] ||
        std::abs(reflected.first_moment[d] - source.hit.first_moment[d]) >
            hit_tolerance * cell_size[d]) {
      throw std::invalid_argument(
          "Reflected transport first moment does not close.");
    }
  }
}

bool InBox(CellIndex const& cell, ReflectedTransportBoxData const& box) {
  for (int d = 0; d < 3; ++d) {
    if (cell[d] < box.box_lower[d] || cell[d] > box.box_upper[d]) {
      return false;
    }
  }
  return true;
}

void Canonicalize(ReflectedTransportBoxData& box) {
  if (box.level < 0 || box.box_id < 0) {
    throw std::invalid_argument("Invalid reflected transport box identity.");
  }
  CellVolume(box.cell_size);
  for (int d = 0; d < 3; ++d) {
    if (box.box_lower[d] > box.box_upper[d]) {
      throw std::invalid_argument("Invalid reflected transport box geometry.");
    }
  }
  for (TransportSourceData& source : box.sources) {
    if (!InBox(source.source_cell, box)) {
      throw std::invalid_argument(
          "Reflected transport source is outside its owning box.");
    }
    std::sort(
        source.targets.begin(), source.targets.end(),
        [](TransportTargetData const& left, TransportTargetData const& right) {
          return std::tie(left.target_cell, left.outgoing_direction) <
                 std::tie(right.target_cell, right.outgoing_direction);
        });
    CheckSource(source, box.cell_size);
  }
  std::sort(
      box.sources.begin(), box.sources.end(),
      [](TransportSourceData const& left, TransportSourceData const& right) {
        return std::tie(left.source_cell, left.incoming_direction) <
               std::tie(right.source_cell, right.incoming_direction);
      });
  for (std::size_t index = 1; index < box.sources.size(); ++index) {
    if (box.sources[index - 1].source_cell == box.sources[index].source_cell &&
        box.sources[index - 1].incoming_direction ==
            box.sources[index].incoming_direction) {
      throw std::invalid_argument("Duplicate reflected transport source.");
    }
  }
  for (GradientStencilData& gradient : box.gradients) {
    if (!InBox(gradient.source_cell, box) || gradient.neighbors.empty() ||
        gradient.neighbors.size() > 26) {
      throw std::invalid_argument("Invalid population gradient stencil.");
    }
    for (double const coefficient : gradient.source_coefficient) {
      if (!std::isfinite(coefficient)) {
        throw std::invalid_argument("Invalid population gradient coefficient.");
      }
    }
    std::sort(gradient.neighbors.begin(), gradient.neighbors.end(),
              [](GradientNeighborData const& left,
                 GradientNeighborData const& right) {
                return left.cell < right.cell;
              });
    for (std::size_t index = 0; index < gradient.neighbors.size(); ++index) {
      auto const& neighbor = gradient.neighbors[index];
      if (neighbor.cell == gradient.source_cell ||
          (index > 0 && gradient.neighbors[index - 1].cell == neighbor.cell)) {
        throw std::invalid_argument("Duplicate population gradient neighbor.");
      }
      for (double const coefficient : neighbor.coefficient) {
        if (!std::isfinite(coefficient)) {
          throw std::invalid_argument(
              "Invalid population gradient coefficient.");
        }
      }
    }
  }
  std::sort(
      box.gradients.begin(), box.gradients.end(),
      [](GradientStencilData const& left, GradientStencilData const& right) {
        return left.source_cell < right.source_cell;
      });
  std::size_t gradient_index = 0;
  for (std::size_t source_index = 0; source_index < box.sources.size();
       ++source_index) {
    CellIndex const& cell = box.sources[source_index].source_cell;
    if (source_index > 0 && cell == box.sources[source_index - 1].source_cell) {
      continue;
    }
    if (gradient_index == box.gradients.size() ||
        box.gradients[gradient_index].source_cell != cell) {
      throw std::invalid_argument(
          "Population gradients do not match transport sources.");
    }
    ++gradient_index;
  }
  if (gradient_index != box.gradients.size()) {
    throw std::invalid_argument(
        "Population gradients do not match transport sources.");
  }
}

} // namespace lbm3d::case_io::detail
