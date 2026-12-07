#ifndef LBM3D_SURFEL_RUN_CHECKS_H_
#define LBM3D_SURFEL_RUN_CHECKS_H_

#include <AMReX_Box.H>

#include <vector>

namespace lbm3d {

struct SurfelBoxData;

// Sponge widths are stored in L0 cells; geometry and domain use level cells.
void ValidateSurfelSpongeSeparation(std::vector<SurfelBoxData> const& boxes,
                                    amrex::Box const& domain, int inlet_width,
                                    int outlet_width, int level);

} // namespace lbm3d

#endif
