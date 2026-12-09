#ifndef LBM3D_LEGACY_SPONGE_PROFILE_H_
#define LBM3D_LEGACY_SPONGE_PROFILE_H_

#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

namespace lbm3d {

// Maximum dimensionless absorption dt*chi for legacy x-boundary widths.
// Precomputed sparse fields carry their own strengths.
struct SpongeStrengths {
  // TODO(verify): Calibrate against wave reflection and converged sphere loads.
  amrex::Real inlet = 0.15;
  amrex::Real outlet = 0.15;
};

// Width-based x profile for older case packages. Initialization converts it
// to a sparse coefficient field; collision uses only the resulting field.
struct LegacySpongeProfile {
  int lo_x = 0;
  int hi_x = 0;
  int inlet_width = 0;
  int outlet_width = 0;
  amrex::Real inlet_strength = 0.0;
  amrex::Real outlet_strength = 0.0;

  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
  Strength(int i) const noexcept {
    int distance = i - lo_x;
    int width = inlet_width;
    amrex::Real maximum = inlet_strength;
    if (distance >= width) {
      distance = hi_x - i;
      width = outlet_width;
      maximum = outlet_strength;
    }
    if (width == 0 || distance >= width || maximum == 0.0) {
      return 0.0;
    }
    amrex::Real const position = amrex::Real(width - distance) / width;
    return maximum * position * position;
  }
};

} // namespace lbm3d

#endif
