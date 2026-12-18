#include "ChannelCase.H"
#include "ChannelProfile.H"
#include <InitialMacroWriter.H>
#include <PreprocessCase.H>
#include <AMReX_ParmParse.H>
#include <cmath>
#include <stdexcept>

namespace channel {
lbm3d::PreprocessCase MakePreprocessCase() {
  amrex::ParmParse pp("channel");
  ChannelProfile profile{};
  pp.get("centerline", profile.centerline);
  pp.get("exponent", profile.exponent);
  pp.get("streak", profile.streak);
  pp.get("roll", profile.roll);
  pp.get("modulation", profile.modulation);
  pp.get("asymmetric_amplitude", profile.asymmetric);
  pp.get("box_mode_amplitude", profile.box_mode);
  lbm3d::PreprocessCase result;
  auto& drive = result.uniform_body_force.x;
  pp.get("force_x", drive);
  if (!(std::isfinite(drive) && drive > 0 && std::isfinite(profile.exponent) &&
        profile.exponent > 0 && std::isfinite(profile.centerline) &&
        profile.centerline > 0 && std::isfinite(profile.modulation) &&
        std::isfinite(profile.streak) && std::isfinite(profile.roll) &&
        std::isfinite(profile.asymmetric) && std::isfinite(profile.box_mode)))
    throw std::invalid_argument(
        "channel_wmles requires finite initial parameters, positive centerline "
        "velocity, exponent and force.density_x");

  // Validate during preflight before allocating the initial MultiFab.
  // These domains match the pilot's periodic wavelengths and y scaling.
  amrex::Vector<int> counts;
  amrex::Vector<amrex::Real> lower, upper;
  amrex::ParmParse("amr").getarr("n_cell", counts, 0, 3);
  amrex::ParmParse geometry("geometry");
  geometry.getarr("prob_lo", lower, 0, 3);
  geometry.getarr("prob_hi", upper, 0, 3);
  int const half = counts[1] / 2;
  int const length = counts[0] == 12LL * half ? 12 : 6;
  int const span = counts[2] == 6LL * half ? 6 : 3;
  if (half < 4 || counts[1] != 2 * half ||
      counts[0] != static_cast<long long>(length) * half ||
      counts[2] != static_cast<long long>(span) * half ||
      upper[0] - lower[0] != length || upper[1] - lower[1] != 2 ||
      upper[2] - lower[2] != span)
    throw std::invalid_argument(
        "channel_wmles requires domain extents x=6 or 12, y=2, z=3 or 6 and "
        "grid.cell_counts equal to those extents times integer H >= 4");

  result.boundary.lo[1] = result.boundary.hi[1] =
      lbm3d::BoundaryCondition::NoSlipWall;
  result.initial_condition = [=](lbm3d::InitialMacroWriter& writer) {
    writer.Fill([=](int i, int j, int k) noexcept {
      auto const velocity = profile.Velocity(i, j, k, half, length, span);
      return lbm3d::MacroscopicState{1., velocity[0], velocity[1], velocity[2]};
    });
  };
  return result;
}
} // namespace channel
