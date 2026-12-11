#include "NonconvexVoxelMoment.H"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace lbm3d::preprocess {
namespace {

constexpr double cap_boundary_roundoff_ulps = 64.0;
constexpr long double cell_volume_roundoff_ulps = 4096.0L;

using Point2 = std::array<double, 2>;

struct Segment2 {
  Point2 first;
  Point2 last;
};

struct FluxMoments {
  long double volume = 0.0L;
  std::array<long double, 3> first{};
};

struct CapMoments {
  long double area = 0.0L;
  long double first_y = 0.0L;
  long double first_z = 0.0L;
};

Point2 LocalFacePoint(Point3 const& point, VoxelBox const& voxel) {
  return {point[1] - voxel.lower[1], point[2] - voxel.lower[2]};
}

double BoundaryRoundoff(VoxelBox const& voxel) {
  double const scale = std::max(
      {std::abs(voxel.upper[0]), std::abs(voxel.upper[1]),
       std::abs(voxel.upper[2]), voxel.upper[0] - voxel.lower[0],
       voxel.upper[1] - voxel.lower[1], voxel.upper[2] - voxel.lower[2]});
  return cap_boundary_roundoff_ulps * std::numeric_limits<double>::epsilon() *
         scale;
}

bool OnUpperFace(Point3 const& point, VoxelBox const& voxel, double roundoff) {
  return std::abs(point[0] - voxel.upper[0]) <= roundoff;
}

bool OnSquareEdge(Point2 const& point, Point2 const& first, Point2 const& last,
                  double roundoff) {
  Point2 const delta{last[0] - first[0], last[1] - first[1]};
  if (delta[0] == 0.0) {
    return std::abs(point[0] - first[0]) <= roundoff &&
           point[1] >= std::min(first[1], last[1]) - roundoff &&
           point[1] <= std::max(first[1], last[1]) + roundoff;
  }
  return std::abs(point[1] - first[1]) <= roundoff &&
         point[0] >= std::min(first[0], last[0]) - roundoff &&
         point[0] <= std::max(first[0], last[0]) + roundoff;
}

void AddCapEdge(CapMoments& cap, Point2 const& first, Point2 const& last) {
  long double const cross = static_cast<long double>(first[0]) * last[1] -
                            static_cast<long double>(last[0]) * first[1];
  cap.area += cross / 2.0L;
  cap.first_y += (first[0] + last[0]) * cross / 6.0L;
  cap.first_z += (first[1] + last[1]) * cross / 6.0L;
}

void AddSurfacePolygon(FluxMoments& flux, ClippedSurfel const& clipped,
                       VoxelBox const& voxel, bool fluid) {
  Point3 const& anchor = clipped.vertices[0];
  for (std::size_t vertex = 1; vertex + 1 < clipped.vertices.size(); ++vertex) {
    Point3 const& second = clipped.vertices[vertex];
    Point3 const& third = clipped.vertices[vertex + 1];
    long double const signed_yz_area =
        ((static_cast<long double>(second[1]) - anchor[1]) *
             (static_cast<long double>(third[2]) - anchor[2]) -
         (static_cast<long double>(second[2]) - anchor[2]) *
             (static_cast<long double>(third[1]) - anchor[1])) /
        (fluid ? -2.0L : 2.0L);
    std::array<long double, 3> const x{
        static_cast<long double>(anchor[0]) - voxel.lower[0],
        static_cast<long double>(second[0]) - voxel.lower[0],
        static_cast<long double>(third[0]) - voxel.lower[0]};
    std::array<long double, 3> const y{
        static_cast<long double>(anchor[1]) - voxel.lower[1],
        static_cast<long double>(second[1]) - voxel.lower[1],
        static_cast<long double>(third[1]) - voxel.lower[1]};
    std::array<long double, 3> const z{
        static_cast<long double>(anchor[2]) - voxel.lower[2],
        static_cast<long double>(second[2]) - voxel.lower[2],
        static_cast<long double>(third[2]) - voxel.lower[2]};
    long double const sum_x = x[0] + x[1] + x[2];
    long double const sum_y = y[0] + y[1] + y[2];
    long double const sum_z = z[0] + z[1] + z[2];
    flux.volume += signed_yz_area * sum_x / 3.0L;
    flux.first[0] += signed_yz_area *
                     (sum_x * sum_x + x[0] * x[0] + x[1] * x[1] + x[2] * x[2]) /
                     24.0L;
    flux.first[1] += signed_yz_area *
                     (sum_x * sum_y + x[0] * y[0] + x[1] * y[1] + x[2] * y[2]) /
                     12.0L;
    flux.first[2] += signed_yz_area *
                     (sum_x * sum_z + x[0] * z[0] + x[1] * z[1] + x[2] * z[2]) /
                     12.0L;
  }
}

void AddFaceSegments(std::vector<Segment2>& segments,
                     ClippedSurfel const& clipped, VoxelBox const& voxel,
                     double roundoff, bool fluid) {
  Point2 const lower{0.0, 0.0};
  Point2 const upper{voxel.upper[1] - voxel.lower[1],
                     voxel.upper[2] - voxel.lower[2]};
  for (std::size_t edge = 0; edge < clipped.vertices.size(); ++edge) {
    Point3 const& a = clipped.vertices[edge];
    Point3 const& b = clipped.vertices[(edge + 1) % clipped.vertices.size()];
    if (!OnUpperFace(a, voxel, roundoff) || !OnUpperFace(b, voxel, roundoff)) {
      continue;
    }
    Point2 first = LocalFacePoint(a, voxel);
    Point2 last = LocalFacePoint(b, voxel);
    if (first == last) {
      continue;
    }
    bool on_square_boundary = false;
    std::array<Point2, 4> const corners{
        Point2{lower[0], lower[1]}, Point2{upper[0], lower[1]},
        Point2{upper[0], upper[1]}, Point2{lower[0], upper[1]}};
    for (int side = 0; side < 4; ++side) {
      if (OnSquareEdge(first, corners[side], corners[(side + 1) % 4],
                       roundoff) &&
          OnSquareEdge(last, corners[side], corners[(side + 1) % 4],
                       roundoff)) {
        on_square_boundary = true;
      }
    }
    if (on_square_boundary) {
      continue;
    }
    double const orientation = (last[0] - first[0]) * -clipped.normal[2] +
                               (last[1] - first[1]) * clipped.normal[1];
    if ((orientation < 0.0) != fluid) {
      std::swap(first, last);
    }
    segments.push_back({first, last});
  }
}

template <typename Visit>
void VisitCapBoundaryArcs(std::vector<Segment2> const& segments,
                          VoxelBox const& voxel, double roundoff,
                          Visit&& visit) {
  double const width_y = voxel.upper[1] - voxel.lower[1];
  double const width_z = voxel.upper[2] - voxel.lower[2];
  std::array<Point2, 4> const corners{
      {{0.0, 0.0}, {width_y, 0.0}, {width_y, width_z}, {0.0, width_z}}};
  for (int side = 0; side < 4; ++side) {
    Point2 const first = corners[side];
    Point2 const last = corners[(side + 1) % 4];
    Point2 const direction{last[0] - first[0], last[1] - first[1]};
    double const edge_length_squared =
        direction[0] * direction[0] + direction[1] * direction[1];
    std::vector<double> fractions{0.0, 1.0};
    for (Segment2 const& segment : segments) {
      for (Point2 const& point : {segment.first, segment.last}) {
        if (OnSquareEdge(point, first, last, roundoff)) {
          fractions.push_back(
              std::clamp(((point[0] - first[0]) * direction[0] +
                          (point[1] - first[1]) * direction[1]) /
                             edge_length_squared,
                         0.0, 1.0));
        }
      }
    }
    std::sort(fractions.begin(), fractions.end());
    for (std::size_t part = 0; part + 1 < fractions.size(); ++part) {
      if (fractions[part + 1] == fractions[part]) {
        continue;
      }
      double const middle = 0.5 * (fractions[part] + fractions[part + 1]);
      Point3 point{std::nextafter(voxel.upper[0], voxel.lower[0]),
                   voxel.lower[1] + first[0] + middle * direction[0],
                   voxel.lower[2] + first[1] + middle * direction[1]};
      for (int axis = 1; axis < 3; ++axis) {
        if (point[axis] == voxel.lower[axis]) {
          point[axis] = std::nextafter(point[axis], voxel.upper[axis]);
        } else if (point[axis] == voxel.upper[axis]) {
          point[axis] = std::nextafter(point[axis], voxel.lower[axis]);
        }
      }
      Point2 const begin{first[0] + fractions[part] * direction[0],
                         first[1] + fractions[part] * direction[1]};
      Point2 const end{first[0] + fractions[part + 1] * direction[0],
                       first[1] + fractions[part + 1] * direction[1]};
      visit(point, begin, end);
    }
  }
}

CapMoments UpperCap(std::vector<Segment2> const& segments,
                    VoxelBox const& voxel,
                    SolidPointLocation const& inside_solid, bool fluid,
                    double roundoff) {
  CapMoments cap;
  for (Segment2 const& segment : segments) {
    AddCapEdge(cap, segment.first, segment.last);
  }
  VisitCapBoundaryArcs(
      segments, voxel, roundoff,
      [&](Point3 const& point, Point2 const& begin, Point2 const& end) {
        if (inside_solid(point) != fluid) {
          AddCapEdge(cap, begin, end);
        }
      });
  return cap;
}

VolumeMoment Measure(std::vector<Triangle> const& local_triangles,
                     VoxelBox const& voxel,
                     SolidPointLocation const& inside_solid, bool fluid,
                     SurfelTolerances const& tolerances) {
  for (int axis = 0; axis < 3; ++axis) {
    if (!(voxel.upper[axis] > voxel.lower[axis])) {
      throw std::invalid_argument("Nonconvex voxel must have positive width.");
    }
  }
  if (!inside_solid) {
    throw std::invalid_argument("Nonconvex voxel needs solid point location.");
  }
  double const roundoff = BoundaryRoundoff(voxel);
  FluxMoments flux;
  std::vector<Segment2> segments;
  for (Triangle const& triangle : local_triangles) {
    ClippedSurfel const clipped =
        ClipTriangleToVoxel(triangle, voxel, tolerances);
    if (clipped.vertices.empty()) {
      continue;
    }
    AddSurfacePolygon(flux, clipped, voxel, fluid);
    AddFaceSegments(segments, clipped, voxel, roundoff, fluid);
  }
  CapMoments const cap =
      UpperCap(segments, voxel, inside_solid, fluid, roundoff);
  long double const height =
      static_cast<long double>(voxel.upper[0]) - voxel.lower[0];
  flux.volume += height * cap.area;
  flux.first[0] += height * height * cap.area / 2.0L;
  flux.first[1] += height * cap.first_y;
  flux.first[2] += height * cap.first_z;
  long double const cell_volume = height * (voxel.upper[1] - voxel.lower[1]) *
                                  (voxel.upper[2] - voxel.lower[2]);
  long double const guard = cell_volume_roundoff_ulps *
                            std::numeric_limits<double>::epsilon() *
                            cell_volume;
  if (flux.volume < -guard || flux.volume > cell_volume + guard) {
    throw std::runtime_error("Nonconvex voxel has invalid material volume.");
  }
  if (flux.volume <= guard) {
    return {};
  }
  VolumeMoment result;
  result.volume = static_cast<double>(flux.volume);
  for (int axis = 0; axis < 3; ++axis) {
    result.centroid[axis] =
        voxel.lower[axis] + static_cast<double>(flux.first[axis] / flux.volume);
  }
  return result;
}

} // namespace

std::vector<Point3>
NonconvexVoxelCapQueries(std::vector<Triangle> const& local_triangles,
                         VoxelBox const& voxel,
                         SurfelTolerances const& tolerances) {
  double const roundoff = BoundaryRoundoff(voxel);
  std::vector<Segment2> segments;
  for (Triangle const& triangle : local_triangles) {
    ClippedSurfel const clipped =
        ClipTriangleToVoxel(triangle, voxel, tolerances);
    if (!clipped.vertices.empty()) {
      AddFaceSegments(segments, clipped, voxel, roundoff, false);
    }
  }
  std::vector<Point3> queries;
  VisitCapBoundaryArcs(segments, voxel, roundoff,
                       [&](Point3 const& point, Point2 const&, Point2 const&) {
                         queries.push_back(point);
                       });
  return queries;
}

VolumeMoment
NonconvexSolidVoxelMoment(std::vector<Triangle> const& local_triangles,
                          VoxelBox const& voxel,
                          SolidPointLocation const& inside_solid,
                          SurfelTolerances const& tolerances) {
  return Measure(local_triangles, voxel, inside_solid, false, tolerances);
}

VolumeMoment
NonconvexFluidVoxelMoment(std::vector<Triangle> const& local_triangles,
                          VoxelBox const& voxel,
                          SolidPointLocation const& inside_solid,
                          SurfelTolerances const& tolerances) {
  return Measure(local_triangles, voxel, inside_solid, true, tolerances);
}

} // namespace lbm3d::preprocess
