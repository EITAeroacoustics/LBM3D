#ifndef LBM3D_APPLICATION_SURFEL_SURFACE_DENSITY_H_
#define LBM3D_APPLICATION_SURFEL_SURFACE_DENSITY_H_

#include <string>

namespace lbm3d {

class LBM3D;
struct LoadedCasePackage;

// Read and validate the optional final Surfel surface output path.
std::string ReadSurfelSurfaceDensityPath();

// Final-state diagnostic. Reconstruct rho directly at each EB2 facet
// vertex from nearby fluid-side cell densities and write VTK or XDMF.
void WriteSurfelSurfaceDensity(LBM3D const& finest,
                               LoadedCasePackage const& package,
                               std::string const& package_directory,
                               std::string const& output_path,
                               int first_step = -1);

} // namespace lbm3d

#endif
