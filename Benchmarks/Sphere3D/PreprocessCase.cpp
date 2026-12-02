#include "SphereCase.H"

#include <InitialMacroWriter.H>

#include <AMReX.H>
#include <AMReX_ParmParse.H>

#include <array>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace sphere3d {
namespace {

using lbm3d::preprocess::Point3;
using lbm3d::preprocess::SurfaceTriangle;
using lbm3d::preprocess::Triangle;

Point3 SphereMidpoint(Point3 const& a, Point3 const& b) {
  Point3 point{0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])};
  double const inverse_length =
      1.0 / std::sqrt(point[0] * point[0] + point[1] * point[1] +
                      point[2] * point[2]);
  for (double& component : point) {
    component *= inverse_length;
  }
  return point;
}

std::vector<SurfaceTriangle> SphereMesh(Point3 const& center, double radius,
                                        int subdivisions) {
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
      Point3 const& a = face.vertices[0];
      Point3 const& b = face.vertices[1];
      Point3 const& c = face.vertices[2];
      Point3 const ab = SphereMidpoint(a, b);
      Point3 const bc = SphereMidpoint(b, c);
      Point3 const ca = SphereMidpoint(c, a);
      refined.push_back({{a, ab, ca}});
      refined.push_back({{ab, b, bc}});
      refined.push_back({{ca, bc, c}});
      refined.push_back({{ab, bc, ca}});
    }
    faces = std::move(refined);
  }
  std::vector<SurfaceTriangle> surface;
  surface.reserve(faces.size());
  for (std::size_t id = 0; id < faces.size(); ++id) {
    Triangle& face = faces[id];
    for (Point3& vertex : face.vertices) {
      for (int d = 0; d < 3; ++d) {
        vertex[d] = center[d] + radius * vertex[d];
      }
    }
    surface.push_back({static_cast<std::uint64_t>(id), face});
  }
  return surface;
}

} // namespace

lbm3d::PreprocessCase MakePreprocessCase() {
  amrex::ParmParse sphere_pp("sphere");
  double radius = 0.0;
  int subdivisions = 3;
  sphere_pp.get("radius", radius);
  sphere_pp.query("subdivisions", subdivisions);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      std::isfinite(radius) && radius > 0.0 && subdivisions >= 0 &&
          subdivisions <= 7,
      "sphere.radius must be positive and subdivisions must be 0..7.");
  lbm3d::MacroscopicState initial{1.0, 0.0, 0.0, 0.0};
  sphere_pp.query("ux", initial.ux);
  sphere_pp.query("uy", initial.uy);
  sphere_pp.query("uz", initial.uz);
  bool inlet_outlet = false;
  sphere_pp.query("inlet_outlet", inlet_outlet);
  double outlet_density = 1.0;
  sphere_pp.query("outlet_density", outlet_density);
  int sponge_width_cells = 0;
  sphere_pp.query("sponge_width_cells", sponge_width_cells);
  std::array<double, 3> requested_center{};
  std::array<bool, 3> center_given{};
  center_given[0] = sphere_pp.query("center_x", requested_center[0]);
  center_given[1] = sphere_pp.query("center_y", requested_center[1]);
  center_given[2] = sphere_pp.query("center_z", requested_center[2]);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(initial.ux) &&
                                       std::isfinite(initial.uy) &&
                                       std::isfinite(initial.uz),
                                   "sphere initial velocity must be finite.");

  lbm3d::PreprocessCase preprocess_case;
  preprocess_case.boundary.sponge_width_cells = sponge_width_cells;
  if (inlet_outlet) {
    preprocess_case.boundary.lo[0] = lbm3d::BoundaryCondition::VelocityInlet;
    preprocess_case.boundary.hi[0] = lbm3d::BoundaryCondition::PressureOutlet;
    preprocess_case.boundary.inlet_velocity = {initial.ux, initial.uy,
                                               initial.uz};
    preprocess_case.boundary.outlet_density = outlet_density;
  }
  preprocess_case.initial_condition =
      [initial](lbm3d::InitialMacroWriter& writer) {
        writer.Fill([initial] AMREX_GPU_DEVICE(int, int, int) noexcept {
          return initial;
        });
      };
  preprocess_case.surface_triangles = [radius, subdivisions, requested_center,
                                       center_given, sponge_width_cells](
                                          amrex::Geometry const& geometry) {
    Point3 center{};
    for (int d = 0; d < 3; ++d) {
      center[d] = center_given[d]
                      ? requested_center[d]
                      : 0.5 * (geometry.ProbLo(d) + geometry.ProbHi(d));
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          std::isfinite(center[d]) &&
              center[d] - radius > geometry.ProbLo(d) + geometry.CellSize(d) &&
              center[d] + radius < geometry.ProbHi(d) - geometry.CellSize(d),
          "Sphere must be at least one cell from the domain boundary.");
    }
    if (sponge_width_cells > 0) {
      double const layer = (sponge_width_cells + 1) * geometry.CellSize(0);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          center[0] - radius > geometry.ProbLo(0) + layer &&
              center[0] + radius < geometry.ProbHi(0) - layer,
          "Sphere must lie outside both x-boundary sponge layers.");
    }
    return SphereMesh(center, radius, subdivisions);
  };
  return preprocess_case;
}

} // namespace sphere3d
