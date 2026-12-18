#ifndef LBM3D_CHANNEL_PROFILE_H_
#define LBM3D_CHANNEL_PROFILE_H_

#include <AMReX_Array.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>
#include <cmath>

namespace channel {

// Channel benchmark in units of the half-height. The CPU case writer and
// the standalone GPU pilot evaluate the same modes at cell centers.
struct ChannelProfile {
  amrex::Real centerline;
  amrex::Real exponent;
  amrex::Real streak;
  amrex::Real roll;
  amrex::Real modulation;
  amrex::Real asymmetric;
  amrex::Real box_mode;

  AMREX_GPU_HOST_DEVICE amrex::GpuArray<amrex::Real, 3>
  Velocity(int i, int j, int k, int half, int length, int span) const noexcept {
    using amrex::Real;
    constexpr Real pi = 3.141592653589793;
    Real const x = (i + 0.5) / half, y = (j + 0.5) / half, z = (k + 0.5) / half;
    Real const phase = 2 * pi * z + modulation * std::sin(2 * pi * x / 3);
    Real const envelope = std::sin(pi * y / 2);
    Real const mean = centerline * std::pow(y * (2 - y), exponent);
    Real axial = streak * std::cos(4 * pi * z) * envelope;
    if (asymmetric != 0)
      axial += asymmetric * envelope * y * std::sin(2 * pi * z / span);
    // The v,w modes come from stream functions. Keep their amplitudes
    // paired so that their continuous divergence vanishes analytically.
    Real uy = roll * std::cos(phase) * envelope * envelope;
    Real uz = -0.25 * roll * std::sin(phase) * std::sin(pi * y);
    if (box_mode != 0) {
      Real const wave = 2 * pi * (z / span + x / length);
      uy += box_mode * std::cos(wave) * envelope * envelope;
      uz -= 0.25 * box_mode * span * std::sin(wave) * std::sin(pi * y);
    }
    return {mean + axial, uy, uz};
  }
};

} // namespace channel
#endif
