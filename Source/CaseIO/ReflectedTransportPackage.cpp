#include "ReflectedTransportPackage.H"
#include "BufferedTextOutput.H"

#include <D3Q19.H>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <locale>
#include <map>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace lbm3d::case_io {
namespace {

constexpr char const* transport_version = "LBM3D_REFLECTED_TRANSPORT_V1";
constexpr char const* unit_system = "dimensionless";
constexpr double moment_bound_roundoff_ulps = 64.0;
constexpr double direct_roundoff_relative = 1.0e-9;
constexpr double direct_roundoff_max_relative = 5.0e-9;
constexpr double direct_roundoff_voxel_ulps = 16.0;
constexpr double zero_fluid_direct_roundoff_ulps = 2048.0;
using SourceKey = std::pair<CellIndex, int>;
using TargetKey = std::pair<CellIndex, int>;

std::filesystem::path BoxPath(std::string const& directory, int level,
                              int box_id) {
  return std::filesystem::path(directory) / "ReflectedTransport" /
         ("Level_" + std::to_string(level)) / ("Box_" + std::to_string(box_id));
}

void Add(TransportMoment& total, TransportMoment const& part) {
  total.volume += part.volume;
  for (int d = 0; d < 3; ++d) {
    total.first_moment[d] += part.first_moment[d];
  }
}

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

void WriteCell(BufferedTextOutput& output, CellIndex const& cell) {
  for (int const coordinate : cell) {
    output << ' ' << coordinate;
  }
}

void WritePoint(BufferedTextOutput& output, Point3 const& point) {
  for (double const coordinate : point) {
    output << ' ' << coordinate;
  }
}

void WriteMoment(BufferedTextOutput& output, TransportMoment const& moment) {
  output << ' ' << moment.volume;
  WritePoint(output, moment.first_moment);
}

void ReadCell(std::istream& input, CellIndex& cell) {
  for (int& coordinate : cell) {
    input >> coordinate;
  }
}

void ReadPoint(std::istream& input, Point3& point) {
  for (double& coordinate : point) {
    input >> coordinate;
  }
}

void ReadMoment(std::istream& input, TransportMoment& moment) {
  input >> moment.volume;
  ReadPoint(input, moment.first_moment);
}

void ExpectRecord(std::istream& input, char expected) {
  char tag = 0;
  input >> tag;
  if (!input || tag != expected) {
    throw std::runtime_error("Invalid reflected transport record tag.");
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

void WriteReflectedTransportBox(std::string const& directory,
                                ReflectedTransportBoxData box) {
  Canonicalize(box);
  std::filesystem::path const path = BoxPath(directory, box.level, box.box_id);
  std::filesystem::create_directories(path.parent_path());
  std::filesystem::path temporary = path;
  temporary += ".tmp";
  BufferedTextOutput output(temporary.string());
  if (!output.Good()) {
    throw std::runtime_error("Could not create reflected transport box.");
  }
  output << transport_version << ' ' << unit_system << ' ' << box.level << ' '
         << box.box_id;
  WriteCell(output, box.box_lower);
  WriteCell(output, box.box_upper);
  WritePoint(output, box.cell_size);
  output << ' ' << box.sources.size() << ' ' << box.gradients.size() << '\n';
  for (TransportSourceData const& source : box.sources) {
    output << 'S';
    WriteCell(output, source.source_cell);
    output << ' ' << source.incoming_direction;
    WriteMoment(output, source.fluid);
    WriteMoment(output, source.hit);
    WritePoint(output,
               {source.hit_second_moment[0], source.hit_second_moment[1],
                source.hit_second_moment[2]});
    WritePoint(output,
               {source.hit_second_moment[3], source.hit_second_moment[4],
                source.hit_second_moment[5]});
    output << ' ' << source.targets.size() << '\n';
    for (TransportTargetData const& target : source.targets) {
      output << 'T';
      WriteCell(output, target.target_cell);
      output << ' ' << target.outgoing_direction;
      WriteMoment(output, target.moment);
      output << '\n';
    }
  }
  for (GradientStencilData const& gradient : box.gradients) {
    output << 'G';
    WriteCell(output, gradient.source_cell);
    WritePoint(output, gradient.source_coefficient);
    output << ' ' << gradient.neighbors.size() << '\n';
    for (GradientNeighborData const& neighbor : gradient.neighbors) {
      output << 'N';
      WriteCell(output, neighbor.cell);
      WritePoint(output, neighbor.coefficient);
      output << '\n';
    }
  }
  output.Close();
  if (!output.Good()) {
    throw std::runtime_error("Could not finish reflected transport box.");
  }
  std::filesystem::rename(temporary, path);
}

ReflectedTransportBoxData
ReadReflectedTransportBox(std::string const& directory, int level, int box_id) {
  std::ifstream input(BoxPath(directory, level, box_id));
  input.imbue(std::locale::classic());
  if (!input) {
    throw std::runtime_error("Could not read reflected transport box.");
  }
  std::string version;
  std::string units;
  ReflectedTransportBoxData box;
  std::size_t source_count = 0;
  std::size_t gradient_count = 0;
  input >> version >> units >> box.level >> box.box_id;
  ReadCell(input, box.box_lower);
  ReadCell(input, box.box_upper);
  ReadPoint(input, box.cell_size);
  input >> source_count >> gradient_count;
  if (!input || version != transport_version || units != unit_system ||
      box.level != level || box.box_id != box_id) {
    throw std::runtime_error("Invalid reflected transport box header.");
  }
  for (std::size_t index = 0; index < source_count; ++index) {
    ExpectRecord(input, 'S');
    TransportSourceData source;
    std::size_t target_count = 0;
    ReadCell(input, source.source_cell);
    input >> source.incoming_direction;
    ReadMoment(input, source.fluid);
    ReadMoment(input, source.hit);
    for (double& component : source.hit_second_moment) {
      input >> component;
    }
    input >> target_count;
    if (!input) {
      throw std::runtime_error("Incomplete reflected transport source.");
    }
    for (std::size_t target_index = 0; target_index < target_count;
         ++target_index) {
      ExpectRecord(input, 'T');
      TransportTargetData target;
      ReadCell(input, target.target_cell);
      input >> target.outgoing_direction;
      ReadMoment(input, target.moment);
      if (!input) {
        throw std::runtime_error("Incomplete reflected transport target.");
      }
      source.targets.push_back(std::move(target));
    }
    box.sources.push_back(std::move(source));
  }
  for (std::size_t index = 0; index < gradient_count; ++index) {
    ExpectRecord(input, 'G');
    GradientStencilData gradient;
    std::size_t neighbor_count = 0;
    ReadCell(input, gradient.source_cell);
    ReadPoint(input, gradient.source_coefficient);
    input >> neighbor_count;
    if (!input) {
      throw std::runtime_error("Incomplete population gradient stencil.");
    }
    for (std::size_t neighbor_index = 0; neighbor_index < neighbor_count;
         ++neighbor_index) {
      ExpectRecord(input, 'N');
      GradientNeighborData neighbor;
      ReadCell(input, neighbor.cell);
      ReadPoint(input, neighbor.coefficient);
      if (!input) {
        throw std::runtime_error("Incomplete population gradient neighbor.");
      }
      gradient.neighbors.push_back(std::move(neighbor));
    }
    box.gradients.push_back(std::move(gradient));
  }
  std::string extra;
  if (input >> extra) {
    throw std::runtime_error("Extra reflected transport box records.");
  }
  Canonicalize(box);
  return box;
}

} // namespace lbm3d::case_io
