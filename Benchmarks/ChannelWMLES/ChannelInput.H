#ifndef LBM3D_CHANNEL_INPUT_H_
#define LBM3D_CHANNEL_INPUT_H_
#include <CaseRegistry.H>

namespace channel {
inline lbm3d::preprocess::InitialOptions
ReadInitialOptions(lbm3d::input::OptionReader& options,
                   lbm3d::input::Entry const& type, bool refined) {
  if (refined)
    type.Fail("channel_wmles requires a single level for the driven channel");
  options.Read("force.density_x", "channel.force_x").Positive();
  options.Read("initial.centerline_velocity", "channel.centerline").Positive();
  options.Read("initial.profile_exponent", "channel.exponent").Positive();
  options.Read("initial.streak_amplitude", "channel.streak").NumberAt<double>();
  options.Read("initial.roll_amplitude", "channel.roll").NumberAt<double>();
  options.Read("initial.phase_modulation", "channel.modulation")
      .NumberAt<double>();
  options.Read("initial.asymmetric_amplitude", "channel.asymmetric_amplitude")
      .NumberAt<double>();
  options.Read("initial.box_mode_amplitude", "channel.box_mode_amplitude")
      .NumberAt<double>();
  return lbm3d::preprocess::RequiredFaces{"periodic", "no_slip_wall",
                                          "periodic"};
}
} // namespace channel
#endif
