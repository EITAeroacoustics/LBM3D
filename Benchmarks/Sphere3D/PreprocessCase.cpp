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
  double wake_perturbation_amplitude = 0.0;
  sphere_pp.query("wake_perturbation_amplitude", wake_perturbation_amplitude);
  bool inlet_outlet = false;
  sphere_pp.query("inlet_outlet", inlet_outlet);
  bool side_far_field = false;
  sphere_pp.query("side_far_field", side_far_field);
  double outlet_density = 1.0;
  sphere_pp.query("outlet_density", outlet_density);
  int sponge_width_cells = 0;
  sphere_pp.query("sponge_width_cells", sponge_width_cells);
  int inlet_sponge_width_cells = sponge_width_cells;
  int outlet_sponge_width_cells = sponge_width_cells;
  bool const inlet_width_given =
      sphere_pp.query("inlet_sponge_width_cells", inlet_sponge_width_cells);
  bool const outlet_width_given =
      sphere_pp.query("outlet_sponge_width_cells", outlet_sponge_width_cells);
  std::array<double, 3> requested_center{};
  std::array<bool, 3> center_given{};
  center_given[0] = sphere_pp.query("center_x", requested_center[0]);
  center_given[1] = sphere_pp.query("center_y", requested_center[1]);
  center_given[2] = sphere_pp.query("center_z", requested_center[2]);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      std::isfinite(initial.ux) && std::isfinite(initial.uy) &&
          std::isfinite(initial.uz) &&
          std::isfinite(wake_perturbation_amplitude) &&
          wake_perturbation_amplitude >= 0.0,
      "Sphere initial velocity and wake perturbation must be finite; "
      "perturbation amplitude must be nonnegative.");

  lbm3d::PreprocessCase preprocess_case;
  preprocess_case.boundary.inlet_sponge_width_cells = inlet_sponge_width_cells;
  preprocess_case.boundary.outlet_sponge_width_cells =
      outlet_sponge_width_cells;
  preprocess_case.write_split_sponge_widths =
      inlet_width_given || outlet_width_given;
  if (inlet_outlet) {
    preprocess_case.boundary.lo[0] = lbm3d::BoundaryCondition::VelocityInlet;
    preprocess_case.boundary.hi[0] = lbm3d::BoundaryCondition::PressureOutlet;
    preprocess_case.boundary.inlet_velocity = {initial.ux, initial.uy,
                                               initial.uz};
    preprocess_case.boundary.outlet_density = outlet_density;
  }
  if (side_far_field) {
    for (int axis = 1; axis < 3; ++axis) {
      preprocess_case.boundary.lo[axis] = lbm3d::BoundaryCondition::FarField;
      preprocess_case.boundary.hi[axis] = lbm3d::BoundaryCondition::FarField;
    }
    preprocess_case.boundary.inlet_velocity = {initial.ux, initial.uy,
                                               initial.uz};
    preprocess_case.boundary.outlet_density = outlet_density;
  }
  preprocess_case.initial_condition = [initial, radius, requested_center,
                                       center_given,
                                       wake_perturbation_amplitude](
                                          lbm3d::InitialMacroWriter& writer) {
    if (wake_perturbation_amplitude == 0.0) {
      writer.Fill([initial](int, int, int) noexcept { return initial; });
      return;
    }
    auto const& geometry = writer.Geom();
    std::array<double, 3> center{};
    std::array<double, 3> lower{};
    std::array<double, 3> cell_size{};
    for (int axis = 0; axis < 3; ++axis) {
      lower[axis] = geometry.ProbLo(axis);
      cell_size[axis] = geometry.CellSize(axis);
      center[axis] =
          center_given[axis]
              ? requested_center[axis]
              : 0.5 * (geometry.ProbLo(axis) + geometry.ProbHi(axis));
    }
    double const inverse_width = 1.0 / (2.0 * radius);
    double const wake_center_x = center[0] + 3.0 * radius;
    // A localized yz streamfunction gives a divergence-free transverse seed.
    writer.Fill([=](int i, int j, int k) noexcept {
      double const x =
          (lower[0] + (i + 0.5) * cell_size[0] - wake_center_x) * inverse_width;
      double const y =
          (lower[1] + (j + 0.5) * cell_size[1] - center[1]) * inverse_width;
      double const z =
          (lower[2] + (k + 0.5) * cell_size[2] - center[2]) * inverse_width;
      double const envelope = ::exp(-0.5 * (x * x + y * y + z * z));
      auto macro = initial;
      macro.uy += wake_perturbation_amplitude * envelope * (1.0 - z * z);
      macro.uz += wake_perturbation_amplitude * envelope * y * z;
      return macro;
    });
  };
  preprocess_case.surface_triangles = [radius, subdivisions, requested_center,
                                       center_given, inlet_sponge_width_cells,
                                       outlet_sponge_width_cells](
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
    if (inlet_sponge_width_cells > 0 || outlet_sponge_width_cells > 0) {
      double const inlet_layer =
          (inlet_sponge_width_cells > 0 ? inlet_sponge_width_cells + 1 : 0) *
          geometry.CellSize(0);
      double const outlet_layer =
          (outlet_sponge_width_cells > 0 ? outlet_sponge_width_cells + 1 : 0) *
          geometry.CellSize(0);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          center[0] - radius > geometry.ProbLo(0) + inlet_layer &&
              center[0] + radius < geometry.ProbHi(0) - outlet_layer,
          "Sphere must lie outside both x-boundary sponge layers.");
    }
    return SphereMesh(center, radius, subdivisions);
  };
  return preprocess_case;
}

} // namespace sphere3d
