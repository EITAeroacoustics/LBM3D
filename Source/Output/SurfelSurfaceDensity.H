#ifndef LBM3D_APPLICATION_SURFEL_SURFACE_DENSITY_H_
#define LBM3D_APPLICATION_SURFEL_SURFACE_DENSITY_H_

#include <array>
#include <string>
#include <memory>
#include <SurfelData.H>

namespace lbm3d {

class LBM3D;
class OutputMask;
struct CentroidRequest {
  std::array<double, 3> position;
  std::array<int, 3> first;
  std::array<int, 3> last;
};

// Static local facet vertices and the boxes needed for their density stencil.
// Created only if a surface is written. Fluid fields are resampled each frame.
struct SurfaceSamplingPlan {
  std::vector<SurfelBoxData> facets;
  std::vector<int> needed;
  std::vector<std::vector<CentroidRequest>> requests;
};
struct LoadedCasePackage;

// Surface diagnostic. Reconstruct rho directly at each EB2 facet
// centroid from nearby fluid-side cell densities and write Parallel HDF5 with
// an XDMF index.
void WriteSurfelSurfaceDensity(LBM3D const& finest,
                               LoadedCasePackage const& package,
                               std::string const& package_directory,
                               OutputMask const& mask,
                               std::unique_ptr<SurfaceSamplingPlan>& plan,
                               std::string const& output_path,
                               int first_step = -1);

} // namespace lbm3d

#endif
