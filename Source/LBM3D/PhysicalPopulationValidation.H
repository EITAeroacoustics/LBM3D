#ifndef LBM3D_PHYSICAL_POPULATION_VALIDATION_H_
#define LBM3D_PHYSICAL_POPULATION_VALIDATION_H_

#include "PhysicalPopulations.H"

#include <D3Q19.H>

#include <AMReX_Math.H>
#include <AMReX_ParReduce.H>

namespace lbm3d::detail {

struct NoCoveredCells {
  AMREX_GPU_DEVICE bool operator()(int, int, int, int) const noexcept {
    return false;
  }
};

AMREX_GPU_DEVICE AMREX_FORCE_INLINE bool
ValidPhysicalCell(amrex::Real const* populations,
                  PhysicalPopulationReader const& physical, int box, int i,
                  int j, int k) noexcept {
  for (int q = 0; q < d3q19::ndir; ++q) {
    if (!amrex::Math::isfinite(populations[q]) ||
        populations[q] <= amrex::Real(0.0)) {
      return false;
    }
  }
  auto const moments = physical.MomentsFrom(populations, box, i, j, k);
  return amrex::Math::isfinite(moments.rho) && moments.rho > amrex::Real(0.0) &&
         amrex::Math::isfinite(moments.ux) &&
         amrex::Math::isfinite(moments.uy) && amrex::Math::isfinite(moments.uz);
}

template <typename IsCovered>
amrex::Long CountInvalidPhysicalCells(DistributionFab const& distribution,
                                      PhysicalPopulationReader physical,
                                      IsCovered is_covered) {
  auto const stored = distribution.const_arrays();
  return amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum>{}, amrex::TypeList<amrex::Long>{},
      distribution, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> amrex::GpuTuple<amrex::Long> {
        if (is_covered(box, i, j, k)) {
          return {amrex::Long(0)};
        }
        amrex::Real populations[d3q19::ndir];
        physical.ReadCell(stored[box], i, j, k, populations);
        return {ValidPhysicalCell(populations, physical, box, i, j, k)
                    ? amrex::Long(0)
                    : amrex::Long(1)};
      });
}

} // namespace lbm3d::detail

#endif
