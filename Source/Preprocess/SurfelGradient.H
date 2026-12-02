#ifndef LBM3D_PREPROCESS_SURFEL_GRADIENT_H_
#define LBM3D_PREPROCESS_SURFEL_GRADIENT_H_

#include "SurfelGeometry.H"

#include <vector>

namespace lbm3d::preprocess {

struct GradientSample {
  Point3 fluid_centroid;
  double fluid_volume;
};

// Return coefficients beta_x for du/dn = sum_x beta_x*u_x with u_wall=0.
// Empty means that the selected fluid-cell centroids do not span 3D space;
// the preprocessor must then enlarge the neighborhood before writing a plan.
std::vector<double>
NormalGradientWeights(Point3 const& surfel_point, Point3 const& normal,
                      std::vector<GradientSample> const& samples);

} // namespace lbm3d::preprocess

#endif
