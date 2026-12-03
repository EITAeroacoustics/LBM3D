#ifndef LBM3D_COMPOSITE_METRICS_H_
#define LBM3D_COMPOSITE_METRICS_H_

#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>
#include <AMReX_REAL.H>

#include <array>
#include <vector>

namespace lbm3d {

class LBM3D;

struct CompositeMoments {
  amrex::Real mass = 0.0;
  std::array<amrex::Real, 3> momentum{};
  amrex::Real kinetic_energy = 0.0;
};

// Cell-volume integrals over coarse cells outside coarse_region and all fine
// cells. Immersed solid/cut cells remain whole-cell lattice contributions;
// callers must separately apply their fluid-volume correction.
CompositeMoments ComputeCompositeMoments(LBM3D const& coarse, LBM3D const& fine,
                                         amrex::Box const& coarse_region);
// covered_regions[level] is the child footprint in level's index space.
CompositeMoments
ComputeCompositeMoments(std::vector<LBM3D const*> const& levels,
                        std::vector<amrex::Box> const& covered_regions);

// Each BoxArray is the actual child footprint in its parent index space.
CompositeMoments
ComputeCompositeMoments(std::vector<LBM3D const*> const& levels,
                        std::vector<amrex::BoxArray> const& covered_regions);

} // namespace lbm3d

#endif
