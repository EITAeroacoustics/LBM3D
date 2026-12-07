#include "ReflectedTransportFragments.H"

#include <ReflectedTransportPackage.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using lbm3d::case_io::MergeTransportSourceFragments;
using lbm3d::preprocess::BuildDirectionalSurfels;
using lbm3d::preprocess::BuildLocalSurfels;
using lbm3d::preprocess::BuildReflectedTransportFragments;
using lbm3d::preprocess::CellIndex;
using lbm3d::preprocess::CellRegion;
using lbm3d::preprocess::DirectionalSurfel;
using lbm3d::preprocess::Point3;
using lbm3d::preprocess::SurfaceTriangle;
using lbm3d::preprocess::SurfelRecord;
using lbm3d::preprocess::Triangle;
using lbm3d::preprocess::VolumeMoment;

namespace {

void Require(bool condition) {
  if (!condition) {
    throw std::runtime_error("Reflected transport fragment contract failed.");
  }
}

void CheckSplitFacetTransport() {
  double const wall_x = 0.2;
  std::vector<SurfaceTriangle> const triangles{
      {10, Triangle{{Point3{wall_x, 0, 0}, Point3{wall_x, 1, 0},
                     Point3{wall_x, 0, 1}}}},
      {11, Triangle{{Point3{wall_x, 1, 1}, Point3{wall_x, 0, 1},
                     Point3{wall_x, 1, 0}}}}};
  CellRegion const region{{0, 0, 0}, {2, 0, 0}, {0, 0, 0}, {1, 1, 1}};
  auto const surfels = BuildLocalSurfels(triangles, region);
  auto const all_directions =
      BuildDirectionalSurfels(surfels, region.domain_lower, region.cell_size);
  std::vector<DirectionalSurfel> directions;
  for (auto const& direction : all_directions) {
    if (direction.incoming_direction == 2) {
      directions.push_back(direction);
    }
  }
  auto fluid = [=](CellIndex const& cell) -> VolumeMoment {
    if (cell[0] < 0) {
      return {};
    }
    return {cell[0] == 0 ? 0.8 : 1.0,
            {cell[0] == 0 ? 0.6 : cell[0] + 0.5, cell[1] + 0.5, cell[2] + 0.5}};
  };
  auto valid = [](CellIndex const& cell) {
    return cell[0] >= -3 && cell[0] <= 4 && cell[1] >= -3 && cell[1] <= 3 &&
           cell[2] >= -3 && cell[2] <= 3;
  };
  auto all_fragments = BuildReflectedTransportFragments(
      0, surfels, directions, region.domain_lower, region.cell_size, fluid,
      valid);
  auto const unsplit =
      MergeTransportSourceFragments(all_fragments, region.cell_size);
  Require(!unsplit.empty());

  std::vector<lbm3d::case_io::TransportSourceFragment> split_fragments;
  for (int producer = 0; producer < 2; ++producer) {
    std::uint64_t const triangle_id = triangles[producer].id;
    std::vector<SurfelRecord> local_surfels;
    std::vector<DirectionalSurfel> local_directions;
    for (auto const& surfel : surfels) {
      if (surfel.triangle_id == triangle_id) {
        local_surfels.push_back(surfel);
      }
    }
    for (auto const& direction : directions) {
      if (direction.triangle_id == triangle_id) {
        local_directions.push_back(direction);
      }
    }
    auto fragments = BuildReflectedTransportFragments(
        producer, local_surfels, local_directions, region.domain_lower,
        region.cell_size, fluid, valid);
    split_fragments.insert(split_fragments.end(), fragments.begin(),
                           fragments.end());
  }
  std::reverse(split_fragments.begin(), split_fragments.end());
  auto const split =
      MergeTransportSourceFragments(split_fragments, region.cell_size);
  Require(split.size() == unsplit.size());
  for (std::size_t index = 0; index < split.size(); ++index) {
    auto const& left = split[index];
    auto const& right = unsplit[index];
    Require(left.source_cell == right.source_cell);
    Require(left.incoming_direction == right.incoming_direction);
    Require(left.fluid.volume == right.fluid.volume);
    Require(left.fluid.first_moment == right.fluid.first_moment);
    Require(left.hit.volume == right.hit.volume);
    Require(left.hit.first_moment == right.hit.first_moment);
    Require(left.hit_second_moment == right.hit_second_moment);
    Require(left.targets.size() == right.targets.size());
    for (std::size_t target = 0; target < left.targets.size(); ++target) {
      Require(left.targets[target].target_cell ==
              right.targets[target].target_cell);
      Require(left.targets[target].outgoing_direction ==
              right.targets[target].outgoing_direction);
      Require(left.targets[target].moment.volume ==
              right.targets[target].moment.volume);
      Require(left.targets[target].moment.first_moment ==
              right.targets[target].moment.first_moment);
    }
  }

  bool rejected = false;
  try {
    BuildReflectedTransportFragments(
        0, surfels, directions, region.domain_lower, region.cell_size,
        [=](CellIndex const& cell) {
          VolumeMoment moment = fluid(cell);
          if (cell == CellIndex{0, 0, 0}) {
            moment.volume = 0.0;
          }
          return moment;
        },
        valid);
  } catch (std::runtime_error const& error) {
    rejected = std::string(error.what())
                   .find("Positive Surfel support in zero-fluid cell") !=
               std::string::npos;
  }
  Require(rejected);
}

void CheckL5ThinSpherePartition() {
  // Subdivision-5 sphere facet at D/h=96. Its four reflected pieces close to
  // 3.7e-10 relatively, yet differ by only 3.9e-18 of a finest cell volume.
  SurfaceTriangle const face{
      6387,
      Triangle{
          {Point3{101.38085219223974, 97.559435651961891, 93.851840291631262},
           Point3{101.49672835552332, 97.546510174145297, 94.157641819066939},
           Point3{101.47063021705974, 97.243435978028955,
                  93.872543303205418}}}};
  Point3 const width{0.0625, 0.0625, 0.0625};
  CellRegion const region{
      {1623, 1556, 1503}, {1623, 1556, 1503}, {0.0, 0.0, 0.0}, width};
  auto const surfels = BuildLocalSurfels({face}, region);
  Require(surfels.size() == 1);
  auto directions =
      BuildDirectionalSurfels(surfels, region.domain_lower, width);
  auto found = std::find_if(directions.begin(), directions.end(),
                            [](DirectionalSurfel const& direction) {
                              return direction.incoming_direction == 18;
                            });
  Require(found != directions.end());
  DirectionalSurfel direction = *found;
  CellIndex const source{1623, 1557, 1502};
  direction.supports.erase(
      std::remove_if(
          direction.supports.begin(), direction.supports.end(),
          [&](auto const& support) { return support.source_cell != source; }),
      direction.supports.end());
  Require(direction.supports.size() == 1);
  double const cell_volume = width[0] * width[1] * width[2];
  auto fluid = [=](CellIndex const& cell) -> VolumeMoment {
    return {cell_volume,
            {(cell[0] + 0.5) * width[0], (cell[1] + 0.5) * width[1],
             (cell[2] + 0.5) * width[2]}};
  };
  auto const valid = [](CellIndex const&) { return true; };
  auto const fragments = BuildReflectedTransportFragments(
      0, surfels, {direction}, region.domain_lower, width, fluid, valid);
  Require(fragments.size() == 1);
  Require(fragments.front().reflected.size() == 4);
  double sum = 0.0;
  double smallest = cell_volume;
  for (auto const& route : fragments.front().reflected) {
    sum += route.moment.volume;
    smallest = std::min(smallest, route.moment.volume);
  }
  double const support = direction.supports.front().moment.volume;
  double const allowance =
      std::max(1.0e-10 * support,
               16.0 * std::numeric_limits<double>::epsilon() * cell_volume);
  Require(std::abs(sum - support) < allowance);
  Require(std::abs(sum - smallest - support) > allowance);

  bool rejected_missing_target = false;
  try {
    BuildReflectedTransportFragments(
        0, surfels, {direction}, region.domain_lower, width, fluid,
        [](CellIndex const& cell) {
          return cell != CellIndex{1623, 1556, 1502};
        });
  } catch (std::runtime_error const& error) {
    rejected_missing_target =
        std::string(error.what())
            .find("Reflected target or predecessor leaves") !=
        std::string::npos;
  }
  Require(rejected_missing_target);
}

} // namespace

int main() {
  CheckSplitFacetTransport();
  CheckL5ThinSpherePartition();
}
