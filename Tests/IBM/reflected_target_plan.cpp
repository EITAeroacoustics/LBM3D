#include "ReflectedTargetPlan.H"

#include <D3Q19.H>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using lbm3d::preprocess::BuildDirectionalSurfels;
using lbm3d::preprocess::BuildLocalSurfels;
using lbm3d::preprocess::BuildReflectedTargetPlan;
using lbm3d::preprocess::CellIndex;
using lbm3d::preprocess::CellRegion;
using lbm3d::preprocess::ConvexFluidVoxelMoment;
using lbm3d::preprocess::ConvexSolidVoxelMoment;
using lbm3d::preprocess::Point3;
using lbm3d::preprocess::ReflectedSourcePlan;
using lbm3d::preprocess::SurfaceTriangle;
using lbm3d::preprocess::Triangle;
using lbm3d::preprocess::VolumeMoment;
using lbm3d::preprocess::VoxelBox;

namespace {

bool Near(double value, double expected, double tolerance = 1.0e-10) {
  return std::abs(value - expected) <= tolerance;
}

VoxelBox UnitCell(CellIndex const& cell) {
  return {{double(cell[0]), double(cell[1]), double(cell[2])},
          {double(cell[0] + 1), double(cell[1] + 1), double(cell[2] + 1)}};
}

ReflectedSourcePlan const& Find(std::vector<ReflectedSourcePlan> const& plan,
                                CellIndex const& cell, int q) {
  for (auto const& source : plan) {
    if (source.source_cell == cell && source.incoming_direction == q) {
      return source;
    }
  }
  throw std::runtime_error("Missing expected reflected source plan.");
}

void CheckPlanPartition(ReflectedSourcePlan const& source) {
  double volume = source.direct.volume;
  Point3 first = source.direct.first_moment;
  for (auto const& route : source.reflected) {
    volume += route.source_moment.volume;
    for (int d = 0; d < 3; ++d) {
      first[d] += route.source_moment.first_moment[d];
    }
  }
  assert(Near(volume, source.fluid.volume));
  for (int d = 0; d < 3; ++d) {
    assert(Near(first[d], source.fluid.first_moment[d]));
  }
}

void CheckPlanarWall() {
  double const wall_x = 0.2;
  std::vector<SurfaceTriangle> const triangles{
      {10, Triangle{{Point3{wall_x, 0, 0}, Point3{wall_x, 1, 0},
                     Point3{wall_x, 0, 1}}}},
      {11, Triangle{{Point3{wall_x, 1, 1}, Point3{wall_x, 0, 1},
                     Point3{wall_x, 1, 0}}}}};
  CellRegion const region{{0, 0, 0}, {2, 0, 0}, {0, 0, 0}, {1, 1, 1}};
  auto const surfels = BuildLocalSurfels(triangles, region);
  auto const directions =
      BuildDirectionalSurfels(surfels, region.domain_lower, region.cell_size);
  std::vector<lbm3d::preprocess::DirectionalSurfel> face_directions;
  for (auto const& direction : directions) {
    if (direction.incoming_direction == 2) {
      face_directions.push_back(direction);
    }
  }
  auto fluid = [=](CellIndex const& cell) {
    VolumeMoment moment;
    if (cell[0] < 0) {
      return moment;
    }
    moment.volume = cell[0] == 0 ? 1.0 - wall_x : 1.0;
    moment.centroid = {cell[0] == 0 ? 0.5 * (1.0 + wall_x) : cell[0] + 0.5,
                       cell[1] + 0.5, cell[2] + 0.5};
    return moment;
  };
  auto valid = [](CellIndex const& cell) {
    return cell[0] >= -3 && cell[0] <= 4 && cell[1] >= -3 && cell[1] <= 3 &&
           cell[2] >= -3 && cell[2] <= 3;
  };
  auto const plan =
      BuildReflectedTargetPlan(surfels, face_directions, region.domain_lower,
                               region.cell_size, fluid, valid);
  auto const& inner = Find(plan, {0, 0, 0}, 2);
  auto const& outer = Find(plan, {1, 0, 0}, 2);
  assert(inner.direct_target_cell == (CellIndex{-1, 0, 0}));
  assert(outer.direct_target_cell == (CellIndex{0, 0, 0}));
  assert(Near(inner.fluid.volume, 0.8));
  assert(Near(inner.direct.volume, 0.0));
  assert(Near(outer.fluid.volume, 1.0));
  assert(Near(outer.direct.volume, 0.8));
  assert(Near(outer.direct.first_moment[0], 0.48));
  bool saw_split_target = false;
  for (auto const& route : inner.reflected) {
    saw_split_target = saw_split_target || route.target_cell[0] == 1;
    assert(route.target_cell[0] == 0 || route.target_cell[0] == 1);
  }
  assert(saw_split_target);
  for (auto const& source : plan) {
    CheckPlanPartition(source);
  }

  std::vector<lbm3d::preprocess::DirectionalSurfel> selected;
  for (auto const& direction : face_directions) {
    auto copy = direction;
    copy.supports.clear();
    for (auto const& support : direction.supports) {
      if (support.source_cell == (CellIndex{1, 0, 0})) {
        copy.supports.push_back(support);
      }
    }
    if (!copy.supports.empty()) {
      selected.push_back(std::move(copy));
    }
  }
  bool rejected_solid_target = false;
  try {
    BuildReflectedTargetPlan(
        surfels, selected, region.domain_lower, region.cell_size,
        [=](CellIndex const& cell) {
          VolumeMoment moment = fluid(cell);
          if (cell == (CellIndex{0, 0, 0})) {
            moment.volume = 0.0;
          }
          return moment;
        },
        valid);
  } catch (std::runtime_error const& error) {
    rejected_solid_target =
        std::string(error.what()) == "Reflected target has no fluid volume.";
  }
  assert(rejected_solid_target);

  bool rejected_missing_even_slot = false;
  try {
    BuildReflectedTargetPlan(
        surfels, selected, region.domain_lower, region.cell_size, fluid,
        [](CellIndex const& cell) { return cell[0] >= 0; });
  } catch (std::runtime_error const& error) {
    rejected_missing_even_slot = std::string(error.what()) ==
                                 "Reflected even AA slot leaves the finest "
                                 "valid grid.";
  }
  assert(rejected_missing_even_slot);

  for (double invalid_centroid :
       {std::numeric_limits<double>::quiet_NaN(), 3.0}) {
    bool rejected_invalid_centroid = false;
    try {
      BuildReflectedTargetPlan(
          surfels, selected, region.domain_lower, region.cell_size,
          [=](CellIndex const& cell) {
            VolumeMoment moment = fluid(cell);
            if (cell == (CellIndex{1, 0, 0})) {
              moment.centroid[0] = invalid_centroid;
            }
            return moment;
          },
          valid);
    } catch (std::invalid_argument const& error) {
      rejected_invalid_centroid =
          std::string(error.what()) ==
          "Invalid fluid centroid in reflected target plan.";
    }
    assert(rejected_invalid_centroid);
  }
}

void CheckThinDirectVolume() {
  for (double thin_width : {1.0e-11, 1.0e-12}) {
    double const wall_x = 1.0 - thin_width;
    std::vector<SurfaceTriangle> const triangles{
        {20, Triangle{{Point3{wall_x, 0, 0}, Point3{wall_x, 1, 0},
                       Point3{wall_x, 0, 1}}}},
        {21, Triangle{{Point3{wall_x, 1, 1}, Point3{wall_x, 0, 1},
                       Point3{wall_x, 1, 0}}}}};
    CellRegion const region{{0, 0, 0}, {1, 0, 0}, {0, 0, 0}, {1, 1, 1}};
    auto const surfels = BuildLocalSurfels(triangles, region);
    auto const directions =
        BuildDirectionalSurfels(surfels, region.domain_lower, region.cell_size);
    std::vector<lbm3d::preprocess::DirectionalSurfel> selected;
    for (auto const& direction : directions) {
      if (direction.incoming_direction != 2) {
        continue;
      }
      auto copy = direction;
      copy.supports.clear();
      for (auto const& support : direction.supports) {
        if (support.source_cell == (CellIndex{1, 0, 0})) {
          copy.supports.push_back(support);
        }
      }
      if (!copy.supports.empty()) {
        selected.push_back(std::move(copy));
      }
    }
    auto fluid = [=](CellIndex const& cell) {
      VolumeMoment moment;
      if (cell[0] < 0) {
        return moment;
      }
      moment.volume = cell[0] == 0 ? 1.0 - wall_x : 1.0;
      moment.centroid = {cell[0] == 0 ? 0.5 * (wall_x + 1.0) : cell[0] + 0.5,
                         cell[1] + 0.5, cell[2] + 0.5};
      return moment;
    };
    auto const plan = BuildReflectedTargetPlan(
        surfels, selected, region.domain_lower, region.cell_size, fluid,
        [](CellIndex const& cell) {
          return cell[0] >= -2 && cell[0] <= 3 && cell[1] >= -2 &&
                 cell[1] <= 2 && cell[2] >= -2 && cell[2] <= 2;
        });
    auto const& source = Find(plan, {1, 0, 0}, 2);
    double const exact_volume = 1.0 - wall_x;
    double const exact_first_moment = exact_volume * (1.0 - 0.5 * exact_volume);
    double const exact_mass =
        exact_volume + 0.1 * (exact_first_moment - 0.5 * exact_volume);
    double const actual_mass =
        source.direct.volume +
        0.1 * (source.direct.first_moment[0] - 0.5 * source.direct.volume);
    assert(source.direct.volume > 0.0);
    assert(std::abs(source.direct.volume - exact_volume) / exact_volume <
           5.0e-4);
    assert(std::abs(actual_mass - exact_mass) / exact_mass < 5.0e-4);
    CheckPlanPartition(source);
  }
}

void CheckClosedConvexBody() {
  Point3 const center{1.3, 1.4, 1.5};
  double const radius = 0.8;
  std::vector<SurfaceTriangle> surface;
  for (int sx : {-1, 1}) {
    for (int sy : {-1, 1}) {
      for (int sz : {-1, 1}) {
        Triangle face{{Point3{center[0] + sx * radius, center[1], center[2]},
                       Point3{center[0], center[1] + sy * radius, center[2]},
                       Point3{center[0], center[1], center[2] + sz * radius}}};
        if (sx * sy * sz < 0) {
          std::swap(face.vertices[1], face.vertices[2]);
        }
        surface.push_back({100 + surface.size(), face});
      }
    }
  }
  CellRegion const region{{0, 0, 0}, {2, 2, 2}, {0, 0, 0}, {1, 1, 1}};
  auto const surfels = BuildLocalSurfels(surface, region);
  auto const directions =
      BuildDirectionalSurfels(surfels, region.domain_lower, region.cell_size);
  std::vector<Triangle> triangles;
  for (auto const& face : surface) {
    triangles.push_back(face.geometry);
  }
  auto fluid = [&](CellIndex const& cell) {
    VoxelBox const voxel = UnitCell(cell);
    VolumeMoment const solid = ConvexSolidVoxelMoment(triangles, voxel);
    VolumeMoment result;
    result.volume = 1.0 - solid.volume;
    if (result.volume > 0.0) {
      for (int d = 0; d < 3; ++d) {
        result.centroid[d] =
            (cell[d] + 0.5 - solid.volume * solid.centroid[d]) / result.volume;
      }
    }
    return result;
  };
  auto valid = [](CellIndex const& cell) {
    for (int coordinate : cell) {
      if (coordinate < -3 || coordinate > 5) {
        return false;
      }
    }
    return true;
  };
  auto const plan = BuildReflectedTargetPlan(
      surfels, directions, region.domain_lower, region.cell_size, fluid, valid);
  assert(!plan.empty());
  std::size_t route_count = 0;
  for (auto const& source : plan) {
    CheckPlanPartition(source);
    for (auto const& route : source.reflected) {
      ++route_count;
      assert(fluid(route.target_cell).volume > 0.0);
    }
  }
  assert(route_count > plan.size());

  // Uniform populations must remain uniform at every physical target and
  // direction, including targets whose direct predecessor is a solid cell.
  for (int z = 0; z <= 2; ++z) {
    for (int y = 0; y <= 2; ++y) {
      for (int x = 0; x <= 2; ++x) {
        CellIndex const target{x, y, z};
        double const target_volume = fluid(target).volume;
        if (target_volume <= 0.0) {
          continue;
        }
        for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
          double arriving_volume = target_volume; // q=0 stays in this cell.
          if (q != 0) {
            CellIndex const predecessor{x - lbm3d::d3q19::cx[q],
                                        y - lbm3d::d3q19::cy[q],
                                        z - lbm3d::d3q19::cz[q]};
            arriving_volume = fluid(predecessor).volume;
            for (auto const& source : plan) {
              if (source.source_cell == predecessor &&
                  source.incoming_direction == q) {
                arriving_volume = source.direct.volume;
              }
            }
            for (auto const& source : plan) {
              if (lbm3d::d3q19::opposite[source.incoming_direction] == q) {
                for (auto const& route : source.reflected) {
                  if (route.target_cell == target) {
                    arriving_volume += route.source_moment.volume;
                  }
                }
              }
            }
          }
          assert(std::abs(arriving_volume - target_volume) < 1.0e-12);
        }
      }
    }
  }

  auto reversed_surfels = surfels;
  auto reversed_directions = directions;
  std::reverse(reversed_surfels.begin(), reversed_surfels.end());
  std::reverse(reversed_directions.begin(), reversed_directions.end());
  auto const reordered = BuildReflectedTargetPlan(
      reversed_surfels, reversed_directions, region.domain_lower,
      region.cell_size, fluid, valid);
  assert(reordered.size() == plan.size());
  for (std::size_t index = 0; index < plan.size(); ++index) {
    auto const& a = plan[index];
    auto const& b = reordered[index];
    assert(a.source_cell == b.source_cell);
    assert(a.incoming_direction == b.incoming_direction);
    assert(a.direct.volume == b.direct.volume);
    assert(a.direct.first_moment == b.direct.first_moment);
    assert(a.reflected.size() == b.reflected.size());
    for (std::size_t route = 0; route < a.reflected.size(); ++route) {
      assert(a.reflected[route].target_cell == b.reflected[route].target_cell);
      assert(a.reflected[route].source_moment.volume ==
             b.reflected[route].source_moment.volume);
      assert(a.reflected[route].source_moment.first_moment ==
             b.reflected[route].source_moment.first_moment);
    }
  }
}

Point3 SphereMidpoint(Point3 const& a, Point3 const& b) {
  Point3 midpoint{};
  double length_squared = 0.0;
  for (int d = 0; d < 3; ++d) {
    midpoint[d] = 0.5 * (a[d] + b[d]);
    length_squared += midpoint[d] * midpoint[d];
  }
  double const inverse_length = 1.0 / std::sqrt(length_squared);
  for (double& coordinate : midpoint) {
    coordinate *= inverse_length;
  }
  return midpoint;
}

std::vector<Triangle> SphereTriangles(Point3 const& center, double radius,
                                      int subdivisions) {
  std::vector<Triangle> faces;
  for (int sx : {-1, 1}) {
    for (int sy : {-1, 1}) {
      for (int sz : {-1, 1}) {
        Triangle face{{Point3{double(sx), 0, 0}, Point3{0, double(sy), 0},
                       Point3{0, 0, double(sz)}}};
        if (sx * sy * sz < 0) {
          std::swap(face.vertices[1], face.vertices[2]);
        }
        faces.push_back(face);
      }
    }
  }
  for (int level = 0; level < subdivisions; ++level) {
    std::vector<Triangle> next;
    next.reserve(4 * faces.size());
    for (Triangle const& face : faces) {
      auto const& a = face.vertices[0];
      auto const& b = face.vertices[1];
      auto const& c = face.vertices[2];
      Point3 const ab = SphereMidpoint(a, b);
      Point3 const bc = SphereMidpoint(b, c);
      Point3 const ca = SphereMidpoint(c, a);
      next.push_back({{a, ab, ca}});
      next.push_back({{ab, b, bc}});
      next.push_back({{ca, bc, c}});
      next.push_back({{ab, bc, ca}});
    }
    faces = std::move(next);
  }
  for (Triangle& face : faces) {
    for (Point3& vertex : face.vertices) {
      for (int d = 0; d < 3; ++d) {
        vertex[d] = center[d] + radius * vertex[d];
      }
    }
  }
  return faces;
}

void CheckSphereRoundoff() {
  auto const triangles = SphereTriangles({0.17, 0.31, 0.43}, 3.25, 3);
  std::vector<SurfaceTriangle> surface;
  for (std::size_t index = 0; index < triangles.size(); ++index) {
    surface.push_back({index, triangles[index]});
  }
  CellRegion const region{{-4, -4, -4}, {4, 4, 4}, {0, 0, 0}, {1, 1, 1}};
  auto const surfels = BuildLocalSurfels(surface, region);
  auto const directions =
      BuildDirectionalSurfels(surfels, region.domain_lower, region.cell_size);
  std::map<CellIndex, VolumeMoment> fluid_cache;
  auto fluid = [&](CellIndex const& cell) {
    auto found = fluid_cache.find(cell);
    if (found == fluid_cache.end()) {
      found =
          fluid_cache
              .emplace(cell, ConvexFluidVoxelMoment(triangles, UnitCell(cell)))
              .first;
    }
    return found->second;
  };
  auto const plan = BuildReflectedTargetPlan(
      surfels, directions, region.domain_lower, region.cell_size, fluid,
      [](CellIndex const& cell) {
        for (int coordinate : cell) {
          if (coordinate < -6 || coordinate > 6) {
            return false;
          }
        }
        return true;
      });
  auto const& positive_roundoff = Find(plan, {-3, -2, -1}, 7);
  auto const& negative_roundoff = Find(plan, {-3, -2, 1}, 7);
  assert(plan.size() > 1000);
  assert(positive_roundoff.reflected.size() > 20);
  assert(positive_roundoff.direct.volume == 0.0);
  assert(negative_roundoff.direct.volume == 0.0);
  CheckPlanPartition(positive_roundoff);
  CheckPlanPartition(negative_roundoff);
  auto affine_mass = [](auto const& moment) {
    return 0.8 * moment.volume + 0.11 * moment.first_moment[0] -
           0.09 * moment.first_moment[1] + 0.06 * moment.first_moment[2];
  };
  for (auto const& source : plan) {
    double routed_mass = affine_mass(source.direct);
    for (auto const& route : source.reflected) {
      routed_mass += affine_mass(route.source_moment);
    }
    assert(std::abs(routed_mass - affine_mass(source.fluid)) < 1.0e-12);
    if (source.direct.volume > 0.0) {
      for (double first_moment : source.direct.first_moment) {
        assert(first_moment >= 0.0);
        assert(first_moment <= source.direct.volume);
      }
    }
  }

  auto check_target = [&](CellIndex const& target, int q) {
    double const target_volume = fluid(target).volume;
    assert(target_volume > 0.0);
    CellIndex const predecessor{target[0] - lbm3d::d3q19::cx[q],
                                target[1] - lbm3d::d3q19::cy[q],
                                target[2] - lbm3d::d3q19::cz[q]};
    double arriving_volume = fluid(predecessor).volume;
    for (auto const& source : plan) {
      if (source.source_cell == predecessor && source.incoming_direction == q) {
        arriving_volume = source.direct.volume;
      }
    }
    for (auto const& source : plan) {
      if (lbm3d::d3q19::opposite[source.incoming_direction] == q) {
        for (auto const& route : source.reflected) {
          if (route.target_cell == target) {
            arriving_volume += route.source_moment.volume;
          }
        }
      }
    }
    assert(std::abs(arriving_volume - target_volume) < 1.0e-11);
  };
  for (auto const* source : {&positive_roundoff, &negative_roundoff}) {
    for (auto const& route : source->reflected) {
      check_target(route.target_cell, lbm3d::d3q19::opposite[7]);
    }
  }
}

} // namespace

int main() {
  CheckPlanarWall();
  CheckThinDirectVolume();
  CheckClosedConvexBody();
  CheckSphereRoundoff();
}
