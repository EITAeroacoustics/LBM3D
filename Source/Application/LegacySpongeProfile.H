#ifndef LBM3D_LEGACY_SPONGE_PROFILE_H_
#define LBM3D_LEGACY_SPONGE_PROFILE_H_

#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

namespace lbm3d {

// Maximum dimensionless absorption dt*chi for legacy x-boundary widths.
// Precomputed sparse fields carry their own strengths.
struct LegacySpongeStrengths {
  // TODO(verify): Calibrate against wave reflection and converged sphere loads.
  amrex::Real inlet = 0.15;
  amrex::Real outlet = 0.15;
};

// Width-based x profile for older case packages. Call Strength only for valid
// domain cells with nonoverlapping widths. The application converts the result
// to a sparse coefficient field before constructing the core solver.
struct LegacySpongeProfile {
  int lo_x = 0;
  int hi_x = 0;
  int inlet_width = 0;
  int outlet_width = 0;
  amrex::Real inlet_strength = 0.0;
  amrex::Real outlet_strength = 0.0;

  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
  Strength(int i) const noexcept {
    int const inlet_distance = i - lo_x;
    if (inlet_distance < inlet_width) {
      amrex::Real const position =
          amrex::Real(inlet_width - inlet_distance) / inlet_width;
      return inlet_strength * position * position;
    }
    int const outlet_distance = hi_x - i;
    if (outlet_distance < outlet_width) {
      amrex::Real const position =
          amrex::Real(outlet_width - outlet_distance) / outlet_width;
      return outlet_strength * position * position;
    }
    return 0.0;
  }
};

} // namespace lbm3d

#endif
