#ifndef LBM3D_PREPROCESS_SURFEL_TYPES_H_
#define LBM3D_PREPROCESS_SURFEL_TYPES_H_

#include <AMReX_INT.H>
#include <array>

namespace lbm3d::preprocess {

using Point3 = std::array<double, 3>;

struct Triangle {
  std::array<Point3, 3> vertices;
};

struct SurfaceTriangle {
  amrex::Long id; // Zero-based binary STL record number.
  Triangle geometry;
};

struct SurfaceBounds {
  Point3 lower;
  Point3 upper;
};

} // namespace lbm3d::preprocess

#endif
