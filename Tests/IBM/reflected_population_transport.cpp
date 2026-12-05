#include "ReflectedPopulationReference.H"
#include "ReflectedTargetReference.H"

#include <D3Q19.H>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using lbm3d::preprocess::BuildDirectionalSurfels;
using lbm3d::preprocess::BuildLocalSurfels;
using lbm3d::preprocess::BuildPopulationGradientPlan;
using lbm3d::preprocess::BuildReflectedTargetPlan;
using lbm3d::preprocess::CellIndex;
using lbm3d::preprocess::CellRegion;
using lbm3d::preprocess::ConvexFluidVoxelMoment;
using lbm3d::preprocess::Point3;
using lbm3d::preprocess::PopulationGradientStencil;
using lbm3d::preprocess::SourceVolumeMoment;
using lbm3d::preprocess::SurfaceTriangle;
using lbm3d::preprocess::Triangle;
using lbm3d::preprocess::VolumeMoment;
using lbm3d::preprocess::VoxelBox;
using lbm3d::test::BuildReflectedPopulationPlan;
using lbm3d::test::EvaluatePopulationSource;
using lbm3d::test::EvaluateReflectedPopulationStep;
using lbm3d::test::PopulationTarget;
using lbm3d::test::PopulationTransportSource;
using lbm3d::test::ReflectedPopulationPlan;

namespace {

VoxelBox UnitCell(CellIndex const& cell) {
  return {{double(cell[0]), double(cell[1]), double(cell[2])},
          {double(cell[0] + 1), double(cell[1] + 1), double(cell[2] + 1)}};
}

std::vector<SurfaceTriangle> InclinedOctahedron() {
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
  return surface;
}

void CheckInclinedSurfaceTransport() {
  auto const surface = InclinedOctahedron();
  CellRegion const region{{0, 0, 0}, {3, 3, 3}, {0, 0, 0}, {1, 1, 1}};
  auto const surfels = BuildLocalSurfels(surface, region);
  auto const directions =
      BuildDirectionalSurfels(surfels, region.domain_lower, region.cell_size);
  std::vector<Triangle> triangles;
  for (auto const& face : surface) {
    triangles.push_back(face.geometry);
  }
  std::map<CellIndex, VolumeMoment> fluid_cache;
  auto fluid = [&](CellIndex const& cell) {
    auto [entry, inserted] = fluid_cache.try_emplace(cell);
    if (inserted) {
      entry->second = ConvexFluidVoxelMoment(triangles, UnitCell(cell));
    }
    return entry->second;
  };
  auto valid = [](CellIndex const& cell) {
    for (int coordinate : cell) {
      if (coordinate < -3 || coordinate > 6) {
        return false;
      }
    }
    return true;
  };
  auto raw = BuildReflectedTargetPlan(surfels, directions, region.domain_lower,
                                      region.cell_size, fluid, valid);
  std::vector<CellIndex> source_cells;
  bool saw_oblique_q = false;
  for (auto const& source : raw) {
    source_cells.push_back(source.source_cell);
    if (source.incoming_direction == 7 && !source.reflected.empty()) {
      saw_oblique_q = true;
    }
  }
  assert(saw_oblique_q);
  auto gradients = BuildPopulationGradientPlan(source_cells, fluid, valid);
  ReflectedPopulationPlan const plan =
      BuildReflectedPopulationPlan(raw, gradients, {1.0, 1.0, 1.0});
  assert(!plan.sources.empty());

  auto weight = [](int q) {
    return double(lbm3d::d3q19::weight_numerators[q]) / 36.0;
  };
  auto uniform = [&](CellIndex const&, int q) { return weight(q); };
  auto const stationary =
      EvaluateReflectedPopulationStep(plan, uniform, fluid, valid);
  assert(!stationary.targets.empty());
  for (auto const& target : stationary.targets) {
    assert(std::abs(target.population - weight(target.target.direction)) <
           1.0e-11);
  }
  for (double limiter : stationary.source_limiters) {
    assert(limiter == 1.0);
  }

  Point3 const slope{0.001, -0.002, 0.003};
  auto affine = [&](CellIndex const& cell, int q) {
    Point3 const point = fluid(cell).centroid;
    return weight(q) * (1.0 + slope[0] * point[0] + slope[1] * point[1] +
                        slope[2] * point[2]);
  };
  for (auto const& source : plan.sources) {
    auto const values = EvaluatePopulationSource(
        source, plan.gradients[source.gradient_index], affine);
    assert(values.limiter == 1.0);
    double const factor = weight(source.incoming_direction);
    double const intercept = factor;
    for (std::size_t route = 0; route < source.routes.size(); ++route) {
      auto const& moment = source.routes[route].moment;
      double expected =
          moment.volume * (intercept + factor * (slope[0] * source.cell[0] +
                                                 slope[1] * source.cell[1] +
                                                 slope[2] * source.cell[2]));
      for (int d = 0; d < 3; ++d) {
        expected += factor * slope[d] * moment.first_moment[d];
      }
      assert(std::abs(values.route_masses[route] - expected) < 1.0e-11);
    }
  }
  auto const transported =
      EvaluateReflectedPopulationStep(plan, affine, fluid, valid);
  assert(transported.targets.size() == stationary.targets.size());
  for (auto const& target : transported.targets) {
    assert(target.population > 0.0);
  }

  std::reverse(raw.begin(), raw.end());
  for (auto& source : raw) {
    std::reverse(source.reflected.begin(), source.reflected.end());
  }
  std::reverse(gradients.begin(), gradients.end());
  auto const reordered =
      BuildReflectedPopulationPlan(raw, gradients, {1.0, 1.0, 1.0});
  assert(reordered.sources.size() == plan.sources.size());
  for (std::size_t source = 0; source < plan.sources.size(); ++source) {
    auto const& a = plan.sources[source];
    auto const& b = reordered.sources[source];
    assert(a.cell == b.cell);
    assert(a.incoming_direction == b.incoming_direction);
    assert(a.routes.size() == b.routes.size());
    for (std::size_t route = 0; route < a.routes.size(); ++route) {
      assert(a.routes[route].target.cell == b.routes[route].target.cell);
      assert(a.routes[route].target.direction ==
             b.routes[route].target.direction);
      assert(a.routes[route].moment.volume == b.routes[route].moment.volume);
      assert(a.routes[route].moment.first_moment ==
             b.routes[route].moment.first_moment);
    }
  }
  auto const reordered_step =
      EvaluateReflectedPopulationStep(reordered, affine, fluid, valid);
  assert(reordered_step.targets.size() == transported.targets.size());
  for (std::size_t index = 0; index < transported.targets.size(); ++index) {
    assert(reordered_step.targets[index].target.cell ==
           transported.targets[index].target.cell);
    assert(reordered_step.targets[index].target.direction ==
           transported.targets[index].target.direction);
    assert(reordered_step.targets[index].population ==
           transported.targets[index].population);
  }
}

void CheckCommonPositivityLimiter() {
  PopulationTransportSource const source{
      {0, 0, 0},
      1,
      {1.0, {0.5, 0.5, 0.5}},
      0,
      {{{{0, 0, 0}, 2}, {0.5, {0.125, 0.25, 0.25}}, true},
       {{{1, 0, 0}, 1}, {0.5, {0.375, 0.25, 0.25}}, false}}};
  PopulationGradientStencil const gradient{
      {0, 0, 0},
      {0.0, 0.0, 0.0},
      {{{-1, 0, 0}, {-0.5, 0.0, 0.0}}, {{1, 0, 0}, {0.5, 0.0, 0.0}}}};
  auto positive = [](CellIndex const& cell, int) {
    return cell[0] == 1 ? 1.0 : 0.01;
  };
  auto const limited = EvaluatePopulationSource(source, gradient, positive);
  assert(limited.limiter > 0.08 && limited.limiter < 0.081);
  assert(limited.route_masses[0] >= 0.0);
  assert(limited.route_masses[1] > 0.0);
  assert(std::abs(limited.route_masses[0] + limited.route_masses[1] - 0.01) <
         1.0e-15);

  bool detected_negative_postcollision = false;
  try {
    EvaluatePopulationSource(source, gradient, [](CellIndex const& cell, int) {
      return cell[0] == 0 ? -0.001 : 0.01;
    });
  } catch (std::runtime_error const&) {
    detected_negative_postcollision = true;
  }
  assert(detected_negative_postcollision);
}

void CheckThinTargetRouteClosure() {
  double const thin_volume = 9.0e-13;
  SourceVolumeMoment const thin_moment{
      thin_volume, {0.5 * thin_volume, 0.5 * thin_volume, 0.5 * thin_volume}};
  PopulationTransportSource const source{
      {0, 0, 0}, 1, thin_moment, 0, {{{{1, 0, 0}, 1}, thin_moment, false}}};
  PopulationGradientStencil const gradient{{0, 0, 0}, {}, {}};
  ReflectedPopulationPlan const plan{{1.0, 1.0, 1.0}, {gradient}, {source}};
  auto const constant = [](CellIndex const&, int) { return 0.1; };
  auto const valid = [](CellIndex const&) { return true; };
  double target_volume = thin_volume;
  auto fluid = [&](CellIndex const& cell) -> VolumeMoment {
    return {cell[0] == 1 ? target_volume : thin_volume,
            {cell[0] + 0.5, cell[1] + 0.5, cell[2] + 0.5}};
  };
  auto const exact =
      EvaluateReflectedPopulationStep(plan, constant, fluid, valid);
  assert(exact.targets.size() == 1);
  assert(std::abs(exact.targets.front().population - 0.1) < 1.0e-15);

  target_volume = 1.0e-12;
  bool rejected_missing_thin_route = false;
  try {
    EvaluateReflectedPopulationStep(plan, constant, fluid, valid);
  } catch (std::runtime_error const& error) {
    rejected_missing_thin_route =
        std::string(error.what()) == "Reflected target volume does not close.";
  }
  assert(rejected_missing_thin_route);
}

void CheckAnisotropicSourceMoment() {
  lbm3d::preprocess::ReflectedSourcePlan source{
      {0, 0, 0},
      1,
      {1, 0, 0},
      {1.0, {1.0, 1.5, 2.0}},
      {0.4, {0.2, 0.6, 0.8}},
      {{7, {0, 0, 0}, {0, 0, 0}, {0.6, {0.8, 0.9, 1.2}}}}};
  PopulationGradientStencil const gradient{{0, 0, 0}, {}, {}};
  auto const good =
      BuildReflectedPopulationPlan({source}, {gradient}, {2.0, 3.0, 4.0});
  assert(good.sources.size() == 1);

  source.fluid.first_moment[2] += 1.0e-12;
  bool rejected_moment_error = false;
  try {
    BuildReflectedPopulationPlan({source}, {gradient}, {2.0, 3.0, 4.0});
  } catch (std::invalid_argument const& error) {
    rejected_moment_error =
        std::string(error.what()) == "Reflected source moment does not close.";
  }
  assert(rejected_moment_error);
}

} // namespace

int main() {
  CheckInclinedSurfaceTransport();
  CheckCommonPositivityLimiter();
  CheckThinTargetRouteClosure();
  CheckAnisotropicSourceMoment();
}
