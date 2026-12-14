#ifndef LBM3D_APPLICATION_SURFEL_SURFACE_DENSITY_H_
#define LBM3D_APPLICATION_SURFEL_SURFACE_DENSITY_H_

#include <string>
#include <memory>
#include <SurfelData.H>

namespace lbm3d {

class LBM3D;
class OutputMask;
// Static local facet vertices and the boxes needed for their density stencil.
// Created only if a surface is written. Fluid fields are resampled each frame.
struct SurfaceSamplingPlan {
  std::vector<SurfelBoxData> facets;
  std::vector<int> needed;
};
struct LoadedCasePackage;

// Read and validate the optional final Surfel surface output path.
std::string ReadSurfelSurfaceDensityPath();

// Final-state diagnostic. Reconstruct rho directly at each EB2 facet
// vertex from nearby fluid-side cell densities and write VTK or XDMF.
void WriteSurfelSurfaceDensity(LBM3D const& finest,
                               LoadedCasePackage const& package,
                               std::string const& package_directory,
                               OutputMask const& mask,
                               std::unique_ptr<SurfaceSamplingPlan>& plan,
                               std::string const& output_path,
                               int first_step = -1);

} // namespace lbm3d

#endif
