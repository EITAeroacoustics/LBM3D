#include <EquilibriumSponge.H>

#include <cmath>
#include <iostream>

int main() {
  lbm3d::EquilibriumSponge sponge;
  sponge.lo_x = 0;
  sponge.hi_x = 31;
  sponge.inlet_width = 4;
  sponge.outlet_width = 6;
  sponge.inlet_strength = 0.3;
  sponge.outlet_strength = 0.4;
  sponge.reference_density = 1.0;
  sponge.reference_ux = 0.02;
  auto close = [](double actual, double expected) {
    return std::abs(actual - expected) < 1.e-13;
  };
  bool valid =
      close(sponge.Strength(0), 0.3) && close(sponge.Strength(31), 0.4) &&
      close(sponge.Strength(4), 0.0) && close(sponge.Strength(25), 0.0) &&
      close(sponge.Strength(16), 0.0);
  for (int i = 1; i < 4; ++i) {
    valid = valid && sponge.Strength(i - 1) > sponge.Strength(i);
  }
  for (int i = 26; i < 31; ++i) {
    valid = valid && sponge.Strength(i) < sponge.Strength(i + 1);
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
                    half * sponge.reference_density * sponge.reference_ux);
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
          close(source_my, -strength * corrected.rho * corrected.uy) &&
          close(source_mz, -strength * corrected.rho * corrected.uz);
  if (!valid) {
    std::cerr
        << "Type II sponge profile or equilibrium-source moments failed\n";
    return 1;
  }
  return 0;
}
