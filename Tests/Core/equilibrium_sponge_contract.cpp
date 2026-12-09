#include <EquilibriumSponge.H>
#include <LegacySpongeProfile.H>

#include <cmath>
#include <iostream>

int main() {
  lbm3d::LegacySpongeProfile profile;
  profile.lo_x = 0;
  profile.hi_x = 31;
  profile.inlet_width = 4;
  profile.outlet_width = 6;
  profile.inlet_strength = 0.3;
  profile.outlet_strength = 0.4;
  lbm3d::EquilibriumSponge sponge;
  sponge.reference_density = 1.0;
  sponge.reference_ux = 0.02;
  sponge.reference_uy = -0.03;
  sponge.reference_uz = 0.04;
  auto close = [](double actual, double expected) {
    return std::abs(actual - expected) < 1.e-13;
  };
  bool valid =
      close(profile.Strength(0), 0.3) && close(profile.Strength(31), 0.4) &&
      close(profile.Strength(4), 0.0) && close(profile.Strength(25), 0.0) &&
      close(profile.Strength(16), 0.0);
  for (int i = 1; i < 4; ++i) {
    valid = valid && profile.Strength(i - 1) > profile.Strength(i);
  }
  for (int i = 26; i < 31; ++i) {
    valid = valid && profile.Strength(i) < profile.Strength(i + 1);
  }
  lbm3d::Moments const raw{1.1, 0.1, -0.02, 0.03};
  double const strength = 0.2;
  auto const corrected = sponge.CorrectedMoments(raw, strength);
  double const half = 0.5 * strength;
  valid = valid &&
          close((1.0 + half) * corrected.rho,
                raw.rho + half * sponge.reference_density) &&
          close((1.0 + half) * corrected.rho * corrected.ux,
                raw.rho * raw.ux +
                    half * sponge.reference_density * sponge.reference_ux) &&
          close((1.0 + half) * corrected.rho * corrected.uy,
                raw.rho * raw.uy +
                    half * sponge.reference_density * sponge.reference_uy) &&
          close((1.0 + half) * corrected.rho * corrected.uz,
                raw.rho * raw.uz +
                    half * sponge.reference_density * sponge.reference_uz);
  double source_mass = 0.0;
  double source_mx = 0.0;
  double source_my = 0.0;
  double source_mz = 0.0;
  for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
    double const weight = double(lbm3d::d3q19::weight_numerators[q]) /
                          lbm3d::d3q19::weight_denominator;
    int const cx = lbm3d::d3q19::cx[q];
    int const cy = lbm3d::d3q19::cy[q];
    int const cz = lbm3d::d3q19::cz[q];
    double const source =
        sponge.SourcePopulation(weight, cx, cy, cz, corrected, strength);
    source_mass += source;
    source_mx += cx * source;
    source_my += cy * source;
    source_mz += cz * source;
  }
  valid = valid &&
          close(source_mass,
                strength * (sponge.reference_density - corrected.rho)) &&
          close(source_mx,
                strength * (sponge.reference_density * sponge.reference_ux -
                            corrected.rho * corrected.ux)) &&
          close(source_my,
                strength * (sponge.reference_density * sponge.reference_uy -
                            corrected.rho * corrected.uy)) &&
          close(source_mz,
                strength * (sponge.reference_density * sponge.reference_uz -
                            corrected.rho * corrected.uz));
  if (!valid) {
    std::cerr
        << "Type II sponge profile or equilibrium-source moments failed\n";
    return 1;
  }
  return 0;
}
