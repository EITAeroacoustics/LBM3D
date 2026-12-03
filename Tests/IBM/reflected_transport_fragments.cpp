#include "ReflectedTransportFragments.H"

#include <algorithm>
#include <cmath>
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

} // namespace

int main() { CheckSplitFacetTransport(); }
