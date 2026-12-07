#include "ReflectedTransportMerge.H"
#include "ReflectedTransportPackagePrivate.H"

#include <D3Q19.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace lbm3d::case_io {
namespace {

constexpr double direct_roundoff_relative = 1.0e-9;
constexpr double direct_roundoff_max_relative = 5.0e-9;
constexpr double direct_roundoff_voxel_ulps = 16.0;
constexpr double zero_fluid_direct_roundoff_ulps = 2048.0;
using SourceKey = std::pair<CellIndex, int>;
using TargetKey = std::pair<CellIndex, int>;
using detail::Add;
using detail::CellVolume;
using detail::CheckMoment;
using detail::CheckSource;
using detail::DirectTarget;
using detail::ReflectedTargetInReach;

bool RouteLess(ReflectedRouteData const& left,
               ReflectedRouteData const& right) {
  return std::tie(left.triangle_id, left.surfel_cell, left.target_cell) <
         std::tie(right.triangle_id, right.surfel_cell, right.target_cell);
}

bool SupportLess(ReflectedSupportData const& left,
                 ReflectedSupportData const& right) {
  return std::tie(left.triangle_id, left.surfel_cell) <
         std::tie(right.triangle_id, right.surfel_cell);
}

void SortFragments(std::vector<ReflectedRouteData>& routes,
                   std::vector<ReflectedSupportData>& supports) {
  std::sort(routes.begin(), routes.end(), RouteLess);
  for (std::size_t index = 1; index < routes.size(); ++index) {
    if (!RouteLess(routes[index - 1], routes[index])) {
      throw std::invalid_argument("Duplicate reflected transport route.");
    }
  }
  std::sort(supports.begin(), supports.end(), SupportLess);
  for (std::size_t index = 1; index < supports.size(); ++index) {
    if (!SupportLess(supports[index - 1], supports[index])) {
      throw std::invalid_argument("Duplicate reflected support moment.");
    }
  }
}

void AddSupportSecondMoment(std::array<double, 6>& total,
                            ReflectedSupportData const& support,
                            TransportMoment const& overlap) {
  if (overlap.volume <= 0.0) {
    throw std::invalid_argument("Reflected support has no volume.");
  }
  constexpr std::array<std::pair<int, int>, 6> pairs{
      {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}}};
  for (std::size_t component = 0; component < pairs.size(); ++component) {
    double const central = support.central_second_moment[component];
    if (!std::isfinite(central) ||
        ((component == 0 || component == 3 || component == 5) &&
         central < 0.0)) {
      throw std::invalid_argument("Invalid reflected support second moment.");
    }
    auto const [row, column] = pairs[component];
    total[component] += central + overlap.first_moment[row] *
                                      overlap.first_moment[column] /
                                      overlap.volume;
  }
}

} // namespace

std::vector<TransportSourceData> MergeTransportSourceFragments(
    std::vector<TransportSourceFragment> fragments, Point3 const& cell_size,
    std::function<bool(CellIndex const&)> const& zero_fluid_direct_target) {
  double const cell_volume = CellVolume(cell_size);
  struct Group {
    CellIndex source_cell;
    int incoming_direction;
    CellIndex direct_target_cell;
    TransportMoment fluid;
    std::vector<ReflectedRouteData> routes;
    std::vector<ReflectedSupportData> supports;
  };
  std::map<SourceKey, Group> groups;
  for (TransportSourceFragment& fragment : fragments) {
    int const q = fragment.incoming_direction;
    if (fragment.producer_box_id < 0 || q <= 0 || q >= d3q19::ndir ||
        fragment.reflected.empty() || fragment.supports.empty() ||
        fragment.direct_target_cell != DirectTarget(fragment.source_cell, q)) {
      throw std::invalid_argument("Invalid reflected transport fragment.");
    }
    CheckMoment(fragment.fluid, cell_size, cell_volume);
    SourceKey const key{fragment.source_cell, q};
    auto [entry, inserted] =
        groups.try_emplace(key, Group{fragment.source_cell,
                                      q,
                                      fragment.direct_target_cell,
                                      fragment.fluid,
                                      {},
                                      {}});
    if (!inserted &&
        (entry->second.direct_target_cell != fragment.direct_target_cell ||
         entry->second.fluid.volume != fragment.fluid.volume ||
         entry->second.fluid.first_moment != fragment.fluid.first_moment)) {
      throw std::invalid_argument(
          "Reflected transport fragments disagree on source geometry.");
    }
    for (ReflectedRouteData& route : fragment.reflected) {
      if (!ReflectedTargetInReach(fragment.source_cell, q, route.target_cell)) {
        throw std::invalid_argument("Reflected target exceeds D3Q19 reach.");
      }
      entry->second.routes.push_back(std::move(route));
    }
    for (ReflectedSupportData& support : fragment.supports) {
      entry->second.supports.push_back(std::move(support));
    }
  }
  // The groups now own the routes and supports; release the input storage.
  std::vector<TransportSourceFragment>().swap(fragments);
  std::vector<TransportSourceData> sources;
  sources.reserve(groups.size());
  for (auto group_it = groups.begin(); group_it != groups.end();) {
    // Release each group before the output source array grows further.
    Group group = std::move(group_it->second);
    group_it = groups.erase(group_it);
    SortFragments(group.routes, group.supports);
    TransportMoment hit;
    for (ReflectedRouteData const& route : group.routes) {
      CheckMoment(route.moment, cell_size, cell_volume);
      if (route.moment.volume <= 0.0) {
        throw std::invalid_argument("Empty reflected transport route.");
      }
      Add(hit, route.moment);
    }
    TransportMoment direct = group.fluid;
    direct.volume -= hit.volume;
    for (int d = 0; d < 3; ++d) {
      direct.first_moment[d] -= hit.first_moment[d];
    }
    // Independently clipped voxel fragments can differ by voxel-scale
    // roundoff even when the remaining fluid volume is a very thin sliver.
    // Bound that allowance by 5e-9 of the actual fluid so a larger missing
    // route is still rejected.
    double const roundoff = std::max(
        direct_roundoff_relative * group.fluid.volume,
        std::min(direct_roundoff_voxel_ulps *
                     std::numeric_limits<double>::epsilon() * cell_volume,
                 direct_roundoff_max_relative * group.fluid.volume));
    auto largest = std::max_element(
        group.routes.begin(), group.routes.end(),
        [](ReflectedRouteData const& left, ReflectedRouteData const& right) {
          return left.moment.volume < right.moment.volume;
        });
    bool const zero_fluid_target =
        direct.volume > 0.0 && zero_fluid_direct_target &&
        zero_fluid_direct_target(group.direct_target_cell);
    double const direct_limit =
        zero_fluid_target
            ? std::min(roundoff, zero_fluid_direct_roundoff_ulps *
                                     std::numeric_limits<double>::epsilon() *
                                     cell_volume)
            : roundoff;
    bool tiny_direct = (direct.volume <= 0.0 || zero_fluid_target) &&
                       std::abs(direct.volume) <= direct_limit;
    for (int d = 0; d < 3; ++d) {
      tiny_direct = tiny_direct && std::abs(direct.first_moment[d]) <=
                                       direct_limit * cell_size[d];
    }
    if (zero_fluid_target && !tiny_direct) {
      std::ostringstream message;
      message.precision(17);
      message << "Direct route into zero-fluid target exceeds roundoff "
              << "source=" << group.source_cell[0] << ','
              << group.source_cell[1] << ',' << group.source_cell[2]
              << " q=" << group.incoming_direction
              << " target=" << group.direct_target_cell[0] << ','
              << group.direct_target_cell[1] << ','
              << group.direct_target_cell[2] << " direct=" << direct.volume
              << " first=" << direct.first_moment[0] << ','
              << direct.first_moment[1] << ',' << direct.first_moment[2]
              << " roundoff_limit=" << direct_limit;
      throw std::invalid_argument(message.str());
    }
    if (tiny_direct) {
      if (largest->moment.volume + direct.volume <= 0.0) {
        throw std::invalid_argument("Reflected roundoff route has no volume.");
      }
      Add(largest->moment, direct);
      direct = {};
    } else if (direct.volume > 0.0) {
      for (int d = 0; d < 3; ++d) {
        double const bounded = std::clamp(direct.first_moment[d], 0.0,
                                          direct.volume * cell_size[d]);
        double const difference = direct.first_moment[d] - bounded;
        if (std::abs(difference) > roundoff * cell_size[d]) {
          throw std::invalid_argument(
              "Direct first moment leaves the source voxel.");
        }
        largest->moment.first_moment[d] += difference;
        direct.first_moment[d] = bounded;
      }
    }
    try {
      CheckMoment(direct, cell_size, cell_volume);
    } catch (std::invalid_argument const& error) {
      std::ostringstream message;
      message.precision(17);
      message << "Direct transport source=" << group.source_cell[0] << ','
              << group.source_cell[1] << ',' << group.source_cell[2]
              << " q=" << group.incoming_direction
              << " fluid=" << group.fluid.volume << " hit=" << hit.volume
              << " direct=" << direct.volume
              << " first=" << direct.first_moment[0] << ','
              << direct.first_moment[1] << ',' << direct.first_moment[2]
              << " roundoff=" << roundoff << ": " << error.what();
      throw std::invalid_argument(message.str());
    }
    hit = {};
    for (ReflectedRouteData const& route : group.routes) {
      CheckMoment(route.moment, cell_size, cell_volume);
      Add(hit, route.moment);
    }
    std::map<TargetKey, TransportMoment> by_target;
    if (direct.volume > 0.0) {
      Add(by_target[{group.direct_target_cell, group.incoming_direction}],
          direct);
    }
    int const opposite = d3q19::opposite[group.incoming_direction];
    for (ReflectedRouteData const& route : group.routes) {
      Add(by_target[{route.target_cell, opposite}], route.moment);
    }
    std::array<double, 6> second_moment{};
    std::size_t support_index = 0;
    std::size_t route_index = 0;
    while (route_index < group.routes.size()) {
      auto const& first = group.routes[route_index];
      if (support_index == group.supports.size() ||
          group.supports[support_index].triangle_id != first.triangle_id ||
          group.supports[support_index].surfel_cell != first.surfel_cell) {
        throw std::invalid_argument(
            "Reflected support moments do not match routes.");
      }
      TransportMoment support_moment;
      do {
        Add(support_moment, group.routes[route_index].moment);
        ++route_index;
      } while (route_index < group.routes.size() &&
               group.routes[route_index].triangle_id == first.triangle_id &&
               group.routes[route_index].surfel_cell == first.surfel_cell);
      AddSupportSecondMoment(second_moment, group.supports[support_index],
                             support_moment);
      ++support_index;
    }
    if (support_index != group.supports.size()) {
      throw std::invalid_argument(
          "Reflected support moments do not match routes.");
    }
    TransportSourceData source{group.source_cell, group.incoming_direction,
                               group.fluid,       hit,
                               second_moment,     {}};
    for (auto const& [target, moment] : by_target) {
      source.targets.push_back({target.first, target.second, moment});
    }
    CheckSource(source, cell_size);
    sources.push_back(std::move(source));
  }
  return sources;
}

} // namespace lbm3d::case_io
