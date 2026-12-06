#ifndef LBM3D_PHYSICAL_POPULATION_VALIDATION_H_
#define LBM3D_PHYSICAL_POPULATION_VALIDATION_H_

#include "PhysicalPopulations.H"

#include <D3Q19.H>

#include <AMReX_Math.H>

namespace lbm3d::detail {

AMREX_GPU_DEVICE AMREX_FORCE_INLINE bool
ValidPhysicalCell(amrex::Real const* populations,
                  PhysicalPopulationReader const& physical) noexcept {
  for (int q = 0; q < d3q19::ndir; ++q) {
    if (!amrex::Math::isfinite(populations[q]) ||
        populations[q] <= amrex::Real(0.0)) {
      return false;
    }
  }
  auto const moments = physical.MomentsFrom(populations);
  return amrex::Math::isfinite(moments.rho) && moments.rho > amrex::Real(0.0) &&
         amrex::Math::isfinite(moments.ux) &&
         amrex::Math::isfinite(moments.uy) && amrex::Math::isfinite(moments.uz);
}

} // namespace lbm3d::detail

#endif
