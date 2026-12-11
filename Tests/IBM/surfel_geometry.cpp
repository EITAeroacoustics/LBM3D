#include "D3Q19.H"
#include "SurfelGeometry.H"

#include <array>
#include <cassert>
#include <cmath>
#include <utility>
#include <vector>

using lbm3d::preprocess::ClippedSurfel;
using lbm3d::preprocess::ClipTriangleToVoxel;
using lbm3d::preprocess::ConvexFluidVoxelMoment;
using lbm3d::preprocess::ConvexSolidVoxelMoment;
using lbm3d::preprocess::Point3;
using lbm3d::preprocess::ReflectedSurfelVoxelMoment;
using lbm3d::preprocess::SurfaceTriangle;
using lbm3d::preprocess::SweptSurfelVoxelMoment;
using lbm3d::preprocess::SweptSurfelVoxelMoments;
using lbm3d::preprocess::Triangle;
using lbm3d::preprocess::VoxelBox;
namespace stencil = lbm3d::d3q19;

namespace {

double SweptSurfelVoxelOverlap(ClippedSurfel const& surfel, Point3 const& sweep,
                               VoxelBox const& voxel) {
  return SweptSurfelVoxelMoment(surfel, sweep, voxel).volume;
}

double ConvexSolidVoxelVolume(std::vector<Triangle> const& surface,
                              VoxelBox const& voxel) {
  return ConvexSolidVoxelMoment(surface, voxel).volume;
}

bool Near(double actual, double expected) {
  return std::abs(actual - expected) < 1.0e-12;
}

Point3 MidpointOnSphere(Point3 const& a, Point3 const& b) {
  Point3 midpoint{0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]),
                  0.5 * (a[2] + b[2])};
  double const length =
      std::sqrt(midpoint[0] * midpoint[0] + midpoint[1] * midpoint[1] +
                midpoint[2] * midpoint[2]);
  for (double& component : midpoint) {
    component /= length;
  }
  return midpoint;
}

std::vector<Triangle> SphereFacets(int subdivisions, Point3 const& center,
                                   double radius) {
  std::vector<Triangle> faces;
  for (int sx : {-1, 1}) {
    for (int sy : {-1, 1}) {
      for (int sz : {-1, 1}) {
        Triangle face{{Point3{double(sx), 0.0, 0.0},
                       Point3{0.0, double(sy), 0.0},
                       Point3{0.0, 0.0, double(sz)}}};
        if (sx * sy * sz < 0) {
          std::swap(face.vertices[1], face.vertices[2]);
        }
        faces.push_back(face);
      }
    }
  }
  for (int level = 0; level < subdivisions; ++level) {
    std::vector<Triangle> refined;
    refined.reserve(4 * faces.size());
    for (Triangle const& face : faces) {
      auto const& a = face.vertices[0];
      auto const& b = face.vertices[1];
      auto const& c = face.vertices[2];
      Point3 const ab = MidpointOnSphere(a, b);
      Point3 const bc = MidpointOnSphere(b, c);
      Point3 const ca = MidpointOnSphere(c, a);
      refined.push_back({{a, ab, ca}});
      refined.push_back({{ab, b, bc}});
      refined.push_back({{ca, bc, c}});
      refined.push_back({{ab, bc, ca}});
    }
    faces = std::move(refined);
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

void CheckFluidSurfaceViews() {
  auto const surface = SphereFacets(1, {0.5, 0.5, 0.5}, 0.8);
  std::vector<SurfaceTriangle> identified;
  identified.reserve(surface.size());
  for (std::size_t index = 0; index < surface.size(); ++index) {
    identified.push_back({index, surface[index]});
  }
  for (int k = -1; k <= 1; ++k) {
    for (int j = -1; j <= 1; ++j) {
      for (int i = -1; i <= 1; ++i) {
        VoxelBox const voxel{{double(i), double(j), double(k)},
                             {double(i + 1), double(j + 1), double(k + 1)}};
        auto const plain = ConvexFluidVoxelMoment(surface, voxel);
        auto const identified_moment =
            ConvexFluidVoxelMoment(identified, voxel);
        assert(plain.volume == identified_moment.volume);
        assert(plain.centroid == identified_moment.centroid);
      }
    }
  }
}

void CheckReflectedPartition(Triangle const& triangle, Point3 const& sweep,
                             int expected_routes) {
  VoxelBox const surfel_box{{-2.0, -2.0, -2.0}, {3.0, 3.0, 3.0}};
  VoxelBox const source{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}};
  auto const surfel = ClipTriangleToVoxel(triangle, surfel_box);
  auto const whole = SweptSurfelVoxelMoment(surfel, sweep, source);
  auto const support_moments = SweptSurfelVoxelMoments(surfel, sweep, source);
  assert(whole.volume > 0.0);
  assert(Near(support_moments.volume, whole.volume));
  for (int d = 0; d < 3; ++d) {
    assert(Near(support_moments.first_moment[d],
                whole.volume * (whole.centroid[d] - source.lower[d])));
  }
  double volume_sum = 0.0;
  Point3 first_moment{};
  int routes = 0;
  double const projected_sweep = surfel.normal[0] * sweep[0] +
                                 surfel.normal[1] * sweep[1] +
                                 surfel.normal[2] * sweep[2];
  for (int k = -2; k <= 3; ++k) {
    for (int j = -2; j <= 3; ++j) {
      for (int i = -2; i <= 3; ++i) {
        VoxelBox const target{{double(i), double(j), double(k)},
                              {double(i + 1), double(j + 1), double(k + 1)}};
        auto const part =
            ReflectedSurfelVoxelMoment(surfel, sweep, source, target);
        if (part.volume <= 1.0e-12) {
          continue;
        }
        ++routes;
        volume_sum += part.volume;
        for (int d = 0; d < 3; ++d) {
          first_moment[d] += part.volume * part.centroid[d];
        }
        double hit_fraction = 0.0;
        for (int d = 0; d < 3; ++d) {
          hit_fraction +=
              surfel.normal[d] * (part.centroid[d] - surfel.vertices[0][d]);
        }
        hit_fraction /= projected_sweep;
        for (int d = 0; d < 3; ++d) {
          double const reflected =
              part.centroid[d] + sweep[d] * (1.0 - 2.0 * hit_fraction);
          assert(reflected >= target.lower[d] - 1.0e-12);
          assert(reflected <= target.upper[d] + 1.0e-12);
        }
      }
    }
  }
  assert(routes == expected_routes);
  assert(Near(volume_sum, whole.volume));
  for (int d = 0; d < 3; ++d) {
    assert(Near(first_moment[d], whole.volume * whole.centroid[d]));
  }
}

void CheckReflectedTouchOnly() {
  Triangle const axis{{Point3{0, 0, 0}, Point3{0, 1, 0}, Point3{0, 0, 1}}};
  VoxelBox const source{{0, 0, 0}, {1, 1, 1}};
  VoxelBox const touching_x{{1, 0, 0}, {2, 1, 1}};
  auto const surfel = ClipTriangleToVoxel(axis, source);
  assert(ReflectedSurfelVoxelMoment(surfel, {1, 0, 0}, source, touching_x)
             .volume == 0.0);
  assert(
      ReflectedSurfelVoxelMoment(surfel, {-1, 0, 0}, source, source).volume ==
      0.0);

  // A sphere facet can end on a source/target grid plane. A touching target
  // must not acquire a spurious positive volume from a zero-thickness cap.
  VoxelBox const facet_cell{{-4, 0, -1}, {-3, 1, 0}};
  VoxelBox const near_source{{-5, 0, -1}, {-4, 1, 0}};
  VoxelBox const touching_z{{-4, 0, 0}, {-3, 1, 1}};
  int checked = 0;
  for (Triangle const& face : SphereFacets(3, {0.17, 0.31, 0.43}, 3.25)) {
    auto const clipped = ClipTriangleToVoxel(face, facet_cell);
    auto const whole = SweptSurfelVoxelMoment(clipped, {-1, 0, 0}, near_source);
    if (whole.volume <= 1.0e-12) {
      continue;
    }
    ++checked;
    double volume_sum = 0.0;
    Point3 first_moment{};
    for (int i = -5; i <= 0; ++i) {
      VoxelBox const target{{double(i), 0, -1}, {double(i + 1), 1, 0}};
      auto const part =
          ReflectedSurfelVoxelMoment(clipped, {-1, 0, 0}, near_source, target);
      volume_sum += part.volume;
      for (int d = 0; d < 3; ++d) {
        first_moment[d] += part.volume * part.centroid[d];
      }
    }
    assert(Near(volume_sum, whole.volume));
    for (int d = 0; d < 3; ++d) {
      assert(Near(first_moment[d], whole.volume * whole.centroid[d]));
    }
    assert(
        ReflectedSurfelVoxelMoment(clipped, {-1, 0, 0}, near_source, touching_z)
            .volume == 0.0);
  }
  assert(checked > 0);
}

void CheckThinReflectedSlab() {
  VoxelBox const source{{0, 0, 0}, {1, 1, 1}};
  VoxelBox const x_neighbor{{1, 0, 0}, {2, 1, 1}};
  for (double const thickness : {1.0e-9, 1.0e-12}) {
    double const wall = 1.0 - thickness;
    lbm3d::preprocess::ClippedSurfel surfel;
    surfel.vertices = {{wall, 0, 0}, {wall, 1, 0}, {wall, 1, 1}, {wall, 0, 1}};
    surfel.centroid = {wall, 0.5, 0.5};
    surfel.normal = {1, 0, 0};
    surfel.area = 1.0;
    auto const whole = SweptSurfelVoxelMoment(surfel, {1, 0, 0}, source);
    auto const route =
        ReflectedSurfelVoxelMoment(surfel, {1, 0, 0}, source, x_neighbor);
    double const expected_volume = 1.0 - wall;
    double const expected_centroid = 0.5 * (1.0 + wall);
    assert(std::abs(whole.volume - expected_volume) < 1.0e-14);
    assert(std::abs(route.volume - expected_volume) < 1.0e-14);
    assert(std::abs(whole.centroid[0] - expected_centroid) < 1.0e-14);
    assert(std::abs(route.centroid[0] - expected_centroid) < 1.0e-14);
    assert(whole.centroid[0] >= wall && whole.centroid[0] <= 1.0);
    assert(route.centroid[0] >= wall && route.centroid[0] <= 1.0);
  }

  // A genuine thin route at the other side of the wall must survive the
  // target-plane touch classification.
  double const wall = 1.0e-12;
  lbm3d::preprocess::ClippedSurfel surfel;
  surfel.vertices = {{wall, 0, 0}, {wall, 1, 0}, {wall, 1, 1}, {wall, 0, 1}};
  surfel.centroid = {wall, 0.5, 0.5};
  surfel.normal = {1, 0, 0};
  surfel.area = 1.0;
  auto const thin_route =
      ReflectedSurfelVoxelMoment(surfel, {1, 0, 0}, source, x_neighbor);
  assert(thin_route.volume > 0.0);
  assert(std::abs(thin_route.volume - wall) < 1.0e-14);
}

void CheckSecondMomentCubeAndSlabs() {
  for (double const base : {0.0, 384.0}) {
    VoxelBox const source{{base, 0.0, 0.0}, {base + 1.0, 1.0, 1.0}};
    for (double const requested_width : {1.0, 1.0e-9, 1.0e-12}) {
      double const wall = source.upper[0] - requested_width;
      double const width = source.upper[0] - wall;
      lbm3d::preprocess::ClippedSurfel surfel;
      surfel.vertices = {{wall, 0.0, 0.0},
                         {wall, 1.0, 0.0},
                         {wall, 1.0, 1.0},
                         {wall, 0.0, 1.0}};
      surfel.centroid = {wall, 0.5, 0.5};
      surfel.normal = {1.0, 0.0, 0.0};
      surfel.area = 1.0;
      auto const moments =
          SweptSurfelVoxelMoments(surfel, {1.0, 0.0, 0.0}, source);
      double const first_x = width * (1.0 - 0.5 * width);
      double const tolerance = 2.0e-12 * width;
      assert(std::abs(moments.volume - width) < tolerance);
      assert(std::abs(moments.first_moment[0] - first_x) < tolerance);
      assert(std::abs(moments.first_moment[1] - 0.5 * width) < tolerance);
      assert(std::abs(moments.first_moment[2] - 0.5 * width) < tolerance);
      auto const& second = moments.central_second_moment;
      assert(std::abs(second.xx - width * width * width / 12.0) <
             2.0e-12 * width * width * width);
      assert(std::abs(second.xy) < tolerance);
      assert(std::abs(second.xz) < tolerance);
      assert(std::abs(second.yy - width / 12.0) < tolerance);
      assert(std::abs(second.yz) < tolerance);
      assert(std::abs(second.zz - width / 12.0) < tolerance);
    }
  }
}

void CheckSecondMomentReflectedPartition() {
  VoxelBox const source{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}};
  lbm3d::preprocess::ClippedSurfel surfel;
  surfel.vertices = {
      {0.5, 0.0, 0.0}, {0.5, 1.0, 0.0}, {0.5, 1.0, 1.0}, {0.5, 0.0, 1.0}};
  surfel.centroid = {0.5, 0.5, 0.5};
  surfel.normal = {1.0, 0.0, 0.0};
  surfel.area = 1.0;
  Point3 const sweep{1.0, 0.0, 0.0};
  auto const whole = SweptSurfelVoxelMoments(surfel, sweep, source);
  double volume = 0.0;
  Point3 first{};
  lbm3d::preprocess::SymmetricSecondMoment second;
  for (int half = 0; half < 2; ++half) {
    double const y_lower = 0.5 * half;
    VoxelBox const source_half{{0.0, y_lower, 0.0}, {1.0, y_lower + 0.5, 1.0}};
    VoxelBox const target_half{{1.0, y_lower, 0.0}, {2.0, y_lower + 0.5, 1.0}};
    auto const part = SweptSurfelVoxelMoments(surfel, sweep, source_half);
    auto const reflected =
        ReflectedSurfelVoxelMoment(surfel, sweep, source_half, target_half);
    assert(Near(reflected.volume, part.volume));
    for (int d = 0; d < 3; ++d) {
      assert(Near(reflected.volume *
                      (reflected.centroid[d] - source_half.lower[d]),
                  part.first_moment[d]));
    }
    Point3 const centroid{part.first_moment[0] / part.volume,
                          y_lower + part.first_moment[1] / part.volume,
                          part.first_moment[2] / part.volume};
    volume += part.volume;
    for (int d = 0; d < 3; ++d) {
      first[d] += part.volume * centroid[d];
    }
    second.xx +=
        part.central_second_moment.xx + part.volume * centroid[0] * centroid[0];
    second.xy +=
        part.central_second_moment.xy + part.volume * centroid[0] * centroid[1];
    second.xz +=
        part.central_second_moment.xz + part.volume * centroid[0] * centroid[2];
    second.yy +=
        part.central_second_moment.yy + part.volume * centroid[1] * centroid[1];
    second.yz +=
        part.central_second_moment.yz + part.volume * centroid[1] * centroid[2];
    second.zz +=
        part.central_second_moment.zz + part.volume * centroid[2] * centroid[2];
  }
  assert(Near(volume, whole.volume));
  for (int d = 0; d < 3; ++d) {
    assert(Near(first[d], whole.first_moment[d]));
  }
  Point3 const centroid{first[0] / volume, first[1] / volume,
                        first[2] / volume};
  assert(Near(second.xx - volume * centroid[0] * centroid[0],
              whole.central_second_moment.xx));
  assert(Near(second.xy - volume * centroid[0] * centroid[1],
              whole.central_second_moment.xy));
  assert(Near(second.xz - volume * centroid[0] * centroid[2],
              whole.central_second_moment.xz));
  assert(Near(second.yy - volume * centroid[1] * centroid[1],
              whole.central_second_moment.yy));
  assert(Near(second.yz - volume * centroid[1] * centroid[2],
              whole.central_second_moment.yz));
  assert(Near(second.zz - volume * centroid[2] * centroid[2],
              whole.central_second_moment.zz));
}

void CheckAffineTorqueMoment() {
  VoxelBox const source{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}};
  lbm3d::preprocess::ClippedSurfel surfel;
  surfel.vertices = {
      {0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 1.0, 1.0}, {0.0, 0.0, 1.0}};
  surfel.centroid = {0.0, 0.5, 0.5};
  surfel.normal = {1.0, 0.0, 0.0};
  surfel.area = 1.0;
  auto const support = SweptSurfelVoxelMoments(surfel, {1.0, 0.0, 0.0}, source);
  Point3 const source_mean{0.25, 0.125, 0.75};
  Point3 const body_center{-0.1, 0.2, 0.3};
  Point3 const gradient{0.11, -0.07, 0.05};
  Point3 const incoming_direction{1.0, 1.0, 0.0};
  double const uniform_population = 0.17;
  Point3 shift{};
  for (int d = 0; d < 3; ++d) {
    shift[d] = support.first_moment[d] / support.volume - source_mean[d];
  }
  auto const& central = support.central_second_moment;
  std::array<Point3, 3> const about_source_mean{
      Point3{central.xx + support.volume * shift[0] * shift[0],
             central.xy + support.volume * shift[0] * shift[1],
             central.xz + support.volume * shift[0] * shift[2]},
      Point3{central.xy + support.volume * shift[1] * shift[0],
             central.yy + support.volume * shift[1] * shift[1],
             central.yz + support.volume * shift[1] * shift[2]},
      Point3{central.xz + support.volume * shift[2] * shift[0],
             central.yz + support.volume * shift[2] * shift[1],
             central.zz + support.volume * shift[2] * shift[2]}};
  std::array<Point3, 3> const analytic_raw{
      Point3{1.0 / 3.0, 1.0 / 4.0, 1.0 / 4.0},
      Point3{1.0 / 4.0, 1.0 / 3.0, 1.0 / 4.0},
      Point3{1.0 / 4.0, 1.0 / 4.0, 1.0 / 3.0}};
  double population_integral = uniform_population * support.volume;
  for (int d = 0; d < 3; ++d) {
    population_integral += support.volume * gradient[d] * shift[d];
    for (int e = 0; e < 3; ++e) {
      double const expected = analytic_raw[d][e] -
                              0.5 * (source_mean[d] + source_mean[e]) +
                              support.volume * source_mean[d] * source_mean[e];
      assert(Near(about_source_mean[d][e], expected));
    }
  }
  Point3 weighted_arm{};
  Point3 analytic_arm{};
  for (int d = 0; d < 3; ++d) {
    weighted_arm[d] = uniform_population * support.volume * shift[d] +
                      (source_mean[d] - body_center[d]) * population_integral;
    analytic_arm[d] =
        uniform_population * 0.5 - body_center[d] * population_integral;
    for (int e = 0; e < 3; ++e) {
      weighted_arm[d] += about_source_mean[d][e] * gradient[e];
      analytic_arm[d] +=
          gradient[e] * (analytic_raw[d][e] - 0.5 * source_mean[e]);
    }
  }
  auto const cross = [](Point3 const& a, Point3 const& b) {
    return Point3{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                  a[0] * b[1] - a[1] * b[0]};
  };
  // Bounceback contributes 2*c*f(r); the wall hit lies along c from r, so
  // its lever arm gives the same cross product as the source point.
  Point3 const torque = cross(weighted_arm, incoming_direction);
  Point3 const analytic_torque = cross(analytic_arm, incoming_direction);
  for (int d = 0; d < 3; ++d) {
    assert(Near(2.0 * torque[d], 2.0 * analytic_torque[d]));
  }
}

void CheckDetailedBalance(std::vector<Triangle> const& surface) {
  VoxelBox const unit{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}};
  std::vector<lbm3d::preprocess::ClippedSurfel> surfels;
  for (Triangle const& triangle : surface) {
    surfels.push_back(ClipTriangleToVoxel(triangle, unit));
  }
  for (auto const& surfel : surfels) {
    for (double direction : {-1.0, 1.0}) {
      Point3 const sweep{direction, direction, 0.0};
      double const projected =
          direction * (surfel.normal[0] + surfel.normal[1]);
      if (projected <= 1.0e-12 * std::sqrt(2.0)) {
        continue;
      }
      double total = 0.0;
      Point3 first_moment{};
      for (int i = -1; i <= 2; ++i) {
        for (int j = -1; j <= 2; ++j) {
          for (int k = -1; k <= 2; ++k) {
            VoxelBox const box{{double(i), double(j), double(k)},
                               {double(i + 1), double(j + 1), double(k + 1)}};
            auto const overlap = SweptSurfelVoxelMoment(surfel, sweep, box);
            total += overlap.volume;
            for (int d = 0; d < 3; ++d) {
              first_moment[d] += overlap.volume * overlap.centroid[d];
            }
          }
        }
      }
      assert(Near(total, surfel.area * projected));
      for (int d = 0; d < 3; ++d) {
        assert(Near(first_moment[d],
                    total * (surfel.centroid[d] + 0.5 * sweep[d])));
      }
    }
  }
  auto voxel_at = [](int i, int j, int k) {
    return VoxelBox{{double(i), double(j), double(k)},
                    {double(i + 1), double(j + 1), double(k + 1)}};
  };
  auto fluid_volume = [&](int i, int j, int k) {
    return 1.0 - ConvexSolidVoxelVolume(surface, voxel_at(i, j, k));
  };
  auto hit_volume = [&](int i, int j, int k, int q) {
    double total = 0.0;
    for (auto const& surfel : surfels) {
      double const approach = stencil::cx[q] * surfel.normal[0] +
                              stencil::cy[q] * surfel.normal[1] +
                              stencil::cz[q] * surfel.normal[2];
      if (approach < 0.0) {
        total += SweptSurfelVoxelOverlap(surfel,
                                         Point3{-double(stencil::cx[q]),
                                                -double(stencil::cy[q]),
                                                -double(stencil::cz[q])},
                                         voxel_at(i, j, k));
      }
    }
    return total;
  };
  for (int i = 0; i <= 1; ++i) {
    for (int j = 0; j <= 1; ++j) {
      for (int k = 0; k <= 1; ++k) {
        for (int q = 1; q < stencil::ndir; ++q) {
          int const source_i = i - stencil::cx[q];
          int const source_j = j - stencil::cy[q];
          int const source_k = k - stencil::cz[q];
          double const direct = fluid_volume(source_i, source_j, source_k) -
                                hit_volume(source_i, source_j, source_k, q);
          double const bounced = hit_volume(i, j, k, stencil::opposite[q]);
          assert(direct >= -1.0e-12);
          assert(Near(direct + bounced, fluid_volume(i, j, k)));
        }
      }
    }
  }
}

} // namespace

int main() {
  CheckFluidSurfaceViews();
  Triangle const axis_partition{
      {Point3{0, 0, 0}, Point3{0, 1, 0}, Point3{0, 0, 1}}};
  Triangle const oblique_partition{
      {Point3{1, 0, 0}, Point3{0, 1, 0}, Point3{0, 0, 1}}};
  Triangle const tilted_partition{{Point3{0.95, -0.2, -0.2},
                                   Point3{0.15, 1.15, -0.1},
                                   Point3{0.05, 0.2, 1.15}}};
  CheckReflectedPartition(axis_partition, {1, 0, 0}, 1);
  CheckReflectedPartition(axis_partition, {1, 1, 0}, 2);
  CheckReflectedPartition(oblique_partition, {1, 0, 0}, 2);
  CheckReflectedPartition(oblique_partition, {1, 1, 0}, 4);
  CheckReflectedPartition(tilted_partition, {1, 0, 0}, 2);
  CheckReflectedPartition(tilted_partition, {1, 1, 0}, 4);
  CheckReflectedTouchOnly();
  CheckThinReflectedSlab();
  CheckSecondMomentCubeAndSlabs();
  CheckSecondMomentReflectedPartition();
  CheckAffineTorqueMoment();

  VoxelBox const unit{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}};

  Triangle const axial{
      {{{0.5, -1.0, -1.0}, {0.5, 3.0, -1.0}, {0.5, -1.0, 3.0}}}};
  auto const square = ClipTriangleToVoxel(axial, unit);
  assert(Near(square.area, 1.0));
  assert(Near(square.centroid[0], 0.5));
  assert(Near(square.centroid[1], 0.5));
  assert(Near(square.centroid[2], 0.5));
  assert(Near(square.normal[0], 1.0));
  VoxelBox const x_neighbor{{1.0, 0.0, 0.0}, {2.0, 1.0, 1.0}};
  assert(Near(SweptSurfelVoxelOverlap(square, {1.0, 0.0, 0.0}, unit), 0.5));
  auto const axial_moment =
      SweptSurfelVoxelMoment(square, {1.0, 0.0, 0.0}, unit);
  assert(Near(axial_moment.volume, 0.5));
  assert(Near(axial_moment.centroid[0], 0.75));
  assert(Near(axial_moment.centroid[1], 0.5));
  assert(Near(axial_moment.centroid[2], 0.5));
  assert(
      Near(SweptSurfelVoxelOverlap(square, {1.0, 0.0, 0.0}, x_neighbor), 0.5));
  assert(SweptSurfelVoxelOverlap(square, {-1.0, 0.0, 0.0}, unit) == 0.0);
  VoxelBox const y_neighbor{{0.0, 1.0, 0.0}, {1.0, 2.0, 1.0}};
  VoxelBox const xy_neighbor{{1.0, 1.0, 0.0}, {2.0, 2.0, 1.0}};
  assert(
      Near(SweptSurfelVoxelOverlap(square, {1.0, 1.0, 0.0}, unit), 3.0 / 8.0));
  auto const diagonal_moment =
      SweptSurfelVoxelMoment(square, {1.0, 1.0, 0.0}, unit);
  assert(Near(diagonal_moment.centroid[0], 13.0 / 18.0));
  assert(Near(diagonal_moment.centroid[1], 11.0 / 18.0));
  assert(Near(diagonal_moment.centroid[2], 0.5));
  assert(Near(SweptSurfelVoxelOverlap(square, {1.0, 1.0, 0.0}, x_neighbor),
              1.0 / 8.0));
  assert(Near(SweptSurfelVoxelOverlap(square, {1.0, 1.0, 0.0}, y_neighbor),
              1.0 / 8.0));
  assert(Near(SweptSurfelVoxelOverlap(square, {1.0, 1.0, 0.0}, xy_neighbor),
              3.0 / 8.0));

  Triangle const oblique{
      {{{3.5, -1.0, -1.0}, {-1.0, 3.5, -1.0}, {-1.0, -1.0, 3.5}}}};
  auto const hexagon = ClipTriangleToVoxel(oblique, unit);
  assert(Near(hexagon.area, 3.0 * std::sqrt(3.0) / 4.0));
  for (int d = 0; d < 3; ++d) {
    assert(Near(hexagon.centroid[d], 0.5));
    assert(Near(hexagon.normal[d], 1.0 / std::sqrt(3.0)));
  }
  assert(
      Near(SweptSurfelVoxelOverlap(hexagon, {1.0, 0.0, 0.0}, unit), 3.0 / 8.0));
  assert(Near(SweptSurfelVoxelOverlap(hexagon, {1.0, 0.0, 0.0}, x_neighbor),
              3.0 / 8.0));
  std::array<Point3, 4> const sweeps{
      Point3{1.0, 0.0, 0.0}, Point3{0.0, 1.0, 0.0}, Point3{0.0, 0.0, 1.0},
      Point3{1.0, 1.0, 0.0}};
  for (auto const& sweep : sweeps) {
    double overlap_sum = 0.0;
    for (int i = -1; i <= 2; ++i) {
      for (int j = -1; j <= 2; ++j) {
        for (int k = -1; k <= 2; ++k) {
          VoxelBox const box{{double(i), double(j), double(k)},
                             {double(i + 1), double(j + 1), double(k + 1)}};
          overlap_sum += SweptSurfelVoxelOverlap(hexagon, sweep, box);
        }
      }
    }
    double const projected_sweep = sweep[0] * hexagon.normal[0] +
                                   sweep[1] * hexagon.normal[1] +
                                   sweep[2] * hexagon.normal[2];
    assert(Near(overlap_sum, hexagon.area * projected_sweep));
  }

  Triangle const lower{{{{0.5, 0.0, 0.0}, {0.5, 1.0, 0.0}, {0.5, 0.0, 1.0}}}};
  Triangle const upper{{{{0.5, 1.0, 1.0}, {0.5, 0.0, 1.0}, {0.5, 1.0, 0.0}}}};
  auto const a = ClipTriangleToVoxel(lower, unit);
  auto const b = ClipTriangleToVoxel(upper, unit);
  assert(Near(a.area, 0.5));
  assert(Near(b.area, 0.5));
  assert(Near(a.area + b.area, square.area));

  Triangle const tiled{{{{1.5, 0.0, 0.0}, {0.0, 1.5, 0.0}, {0.0, 0.0, 1.5}}}};
  double tiled_area = 0.0;
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      for (int k = 0; k < 2; ++k) {
        VoxelBox const box{{double(i), double(j), double(k)},
                           {double(i + 1), double(j + 1), double(k + 1)}};
        tiled_area += ClipTriangleToVoxel(tiled, box).area;
      }
    }
  }
  assert(Near(tiled_area, 1.125 * std::sqrt(3.0)));

  Triangle const grid_face{
      {{{1.0, -1.0, -1.0}, {1.0, 3.0, -1.0}, {1.0, -1.0, 3.0}}}};
  assert(ClipTriangleToVoxel(grid_face, unit).area == 0.0);
  assert(Near(ClipTriangleToVoxel(grid_face, x_neighbor).area, 1.0));

  Triangle const outside{{{{2.0, 0.0, 0.0}, {2.0, 1.0, 0.0}, {2.0, 0.0, 1.0}}}};
  assert(ClipTriangleToVoxel(outside, unit).area == 0.0);

  auto const grid_aligned_sphere = SphereFacets(1, {12.0, 12.0, 12.0}, 5.0);
  VoxelBox const tangent_cell{{14.0, 12.0, 8.0}, {15.0, 13.0, 9.0}};
  assert(ClipTriangleToVoxel(grid_aligned_sphere[18], tangent_cell).area ==
         0.0);

  Point3 const origin{0.0, 0.0, 0.0};
  Point3 const x{1.0, 0.0, 0.0};
  Point3 const y{0.0, 1.0, 0.0};
  Point3 const z{0.0, 0.0, 1.0};
  std::vector<Triangle> const tetrahedron{
      {{x, y, z}}, {{origin, y, x}}, {{origin, x, z}}, {{origin, z, y}}};
  assert(Near(ConvexSolidVoxelVolume(tetrahedron, unit), 1.0 / 6.0));
  auto const tetra_moment = ConvexSolidVoxelMoment(tetrahedron, unit);
  for (double coordinate : tetra_moment.centroid) {
    assert(Near(coordinate, 0.25));
    double const fluid_centroid =
        (0.5 - tetra_moment.volume * coordinate) / (1.0 - tetra_moment.volume);
    assert(Near(fluid_centroid, 11.0 / 20.0));
  }
  VoxelBox const half{{0.0, 0.0, 0.0}, {0.5, 0.5, 0.5}};
  assert(Near(ConvexSolidVoxelVolume(tetrahedron, half), 5.0 / 48.0));
  double solid_volume = 0.0;
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      for (int k = 0; k < 2; ++k) {
        VoxelBox const box{{0.5 * i, 0.5 * j, 0.5 * k},
                           {0.5 * (i + 1), 0.5 * (j + 1), 0.5 * (k + 1)}};
        solid_volume += ConvexSolidVoxelVolume(tetrahedron, box);
      }
    }
  }
  assert(Near(solid_volume, 1.0 / 6.0));
  assert(ConvexSolidVoxelVolume(tetrahedron, xy_neighbor) == 0.0);

  double previous_sphere_volume = 0.0;
  double previous_sphere_area = 0.0;
  double const sphere_radius = 0.45;
  double const sphere_volume = 4.0 * std::acos(-1.0) * sphere_radius *
                               sphere_radius * sphere_radius / 3.0;
  double const sphere_area =
      4.0 * std::acos(-1.0) * sphere_radius * sphere_radius;
  for (int level = 0; level <= 3; ++level) {
    auto const sphere = SphereFacets(level, {0.5, 0.5, 0.5}, sphere_radius);
    for (Triangle const& face : sphere) {
      auto const& a = face.vertices[0];
      auto const& b = face.vertices[1];
      auto const& c = face.vertices[2];
      Point3 const ab{b[0] - a[0], b[1] - a[1], b[2] - a[2]};
      Point3 const ac{c[0] - a[0], c[1] - a[1], c[2] - a[2]};
      Point3 const normal{ab[1] * ac[2] - ab[2] * ac[1],
                          ab[2] * ac[0] - ab[0] * ac[2],
                          ab[0] * ac[1] - ab[1] * ac[0]};
      for (Triangle const& other : sphere) {
        for (Point3 const& vertex : other.vertices) {
          double const side = normal[0] * (vertex[0] - a[0]) +
                              normal[1] * (vertex[1] - a[1]) +
                              normal[2] * (vertex[2] - a[2]);
          assert(side <= 1.0e-12);
        }
      }
    }
    double const volume = ConvexSolidVoxelVolume(sphere, unit);
    auto const sphere_moment = ConvexSolidVoxelMoment(sphere, unit);
    assert(Near(sphere_moment.volume, volume));
    for (double coordinate : sphere_moment.centroid) {
      assert(Near(coordinate, 0.5));
    }
    double mesh_volume = 0.0;
    double mesh_area = 0.0;
    for (Triangle const& face : sphere) {
      auto const& a = face.vertices[0];
      auto const& b = face.vertices[1];
      auto const& c = face.vertices[2];
      mesh_volume += (a[0] * (b[1] * c[2] - b[2] * c[1]) +
                      a[1] * (b[2] * c[0] - b[0] * c[2]) +
                      a[2] * (b[0] * c[1] - b[1] * c[0])) /
                     6.0;
      mesh_area += ClipTriangleToVoxel(face, unit).area;
    }
    assert(Near(volume, mesh_volume));
    assert(volume > previous_sphere_volume);
    assert(volume < sphere_volume);
    assert(mesh_area > previous_sphere_area);
    assert(mesh_area < sphere_area);
    previous_sphere_volume = volume;
    previous_sphere_area = mesh_area;
  }

  CheckDetailedBalance(tetrahedron);
  CheckDetailedBalance(SphereFacets(1, {0.5, 0.5, 0.5}, sphere_radius));
}
