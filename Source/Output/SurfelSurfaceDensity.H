#ifndef LBM3D_APPLICATION_SURFEL_SURFACE_DENSITY_H_
#define LBM3D_APPLICATION_SURFEL_SURFACE_DENSITY_H_

#include "SurfelSampler.H"
#include "MeshLayout.H"
#include <memory>
#include <string>
namespace lbm3d {
struct LoadedCasePackage;
struct SurfaceOutputPlan {
  MomentFrame frame;
  MeshLayout layout;
};

// Surface diagnostic. Reconstruct rho directly at each EB2 facet
// centroid from nearby fluid-side cell densities and write Parallel HDF5 with
// an XDMF index.
void WriteSurfelSurfaceDensity(LBM3D const& finest,
                               LoadedCasePackage const& package,
                               std::string const& package_directory,
                               OutputMask const& mask,
                               std::unique_ptr<SurfaceOutputPlan>& plan,
                               std::string const& output_path, int first_step,
                               CentroidBudget* budget,
                               std::shared_ptr<SurfaceSamplingPlan>& sampling);

} // namespace lbm3d

#endif
