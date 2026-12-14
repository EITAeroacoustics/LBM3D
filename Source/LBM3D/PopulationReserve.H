#ifndef LBM3D_POPULATION_RESERVE_H_
#define LBM3D_POPULATION_RESERVE_H_
#include "Distribution.H"
#include <limits>

namespace lbm3d {
// Near zero the stored deviation is approximately -w. Two FP32 epsilons
// at w cover rounding of the deviation and leave a positive decoded value.
// The additional relative allowance covers FP64 mass accumulation.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE double
PopulationReserve(double weight) noexcept {
#if LBM_DISTRIBUTION_FP32
  return 2. * std::numeric_limits<float>::epsilon() * weight;
#else
  return 1024. * std::numeric_limits<double>::epsilon() * weight;
#endif
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE double
AvailableMass(double mass, double volume, double weight) noexcept {
  return mass * (1. - 1024. * std::numeric_limits<double>::epsilon()) -
         volume * PopulationReserve(weight);
}
} // namespace lbm3d
#endif
