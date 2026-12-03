#ifndef LBM3D_IBM_SURFEL_BOUNCE_H_
#define LBM3D_IBM_SURFEL_BOUNCE_H_

#include "SurfelGather.H"

#include <AMReX_GpuQualifiers.H>

#include <array>
#include <cstdint>
#include <vector>

namespace lbm3d::ibm {

// Mass entering one physical target population before division by its fluid
// volume. The surface identity gives a stable key for later AA writeback.
struct BounceContribution {
  std::uint64_t triangle_id;
  std::array<int, 3> surfel_cell;
  std::array<int, 3> target_cell;
  int incoming_direction;
  int outgoing_direction;
  double mass;
};

struct BounceResult {
  std::vector<BounceContribution> contributions;
  std::array<double, 3> body_impulse{};
  std::array<double, 3> body_torque_impulse{};
  double incoming_mass = 0.0;
  double outgoing_mass = 0.0;
  double maximum_direction_mass_residual = 0.0;
};

struct DirectionBounce {
  double incoming_mass;
  double outgoing_mass;
};

// Shared arithmetic for the CPU contract and the GPU runtime path. Supports
// are ordered identically on every rank and stay in FP64 until AA encoding.
AMREX_GPU_HOST_DEVICE inline DirectionBounce
ScatterDirection(int support_count, int outgoing_x, int outgoing_y,
                 int outgoing_z, double weight, double const* volumes,
                 SurfelSample const* samples, double* outgoing_masses) {
  double overlap_volume = 0.0;
  double incoming_mass = 0.0;
  double mean_density = 0.0;
  double mean_velocity[3]{};
  for (int support = 0; support < support_count; ++support) {
    double const volume = volumes[support];
    overlap_volume += volume;
    incoming_mass += volume * samples[support].post_collision_population;
    mean_density += volume * samples[support].rho;
    for (int axis = 0; axis < 3; ++axis) {
      mean_velocity[axis] += volume * samples[support].velocity[axis];
    }
  }
  double const reflected = incoming_mass / overlap_volume;
  mean_density /= overlap_volume;
  for (double& component : mean_velocity) {
    component /= overlap_volume;
  }
  double const projected_mean = outgoing_x * mean_velocity[0] +
                                outgoing_y * mean_velocity[1] +
                                outgoing_z * mean_velocity[2];
  double const scatter_coefficient =
      3.0 * mean_density * weight * (1.0 + 3.0 * projected_mean);
  double outgoing_mass = 0.0;
  for (int support = 0; support < support_count; ++support) {
    double const velocity_difference =
        outgoing_x * (samples[support].velocity[0] - mean_velocity[0]) +
        outgoing_y * (samples[support].velocity[1] - mean_velocity[1]) +
        outgoing_z * (samples[support].velocity[2] - mean_velocity[2]);
    double const mass = volumes[support] *
                        (reflected + scatter_coefficient * velocity_difference);
    outgoing_masses[support] = mass;
    outgoing_mass += mass;
  }
  return {incoming_mass, outgoing_mass};
}

// Fixed no-slip volume bounce with the current velocity-difference scatter
// candidate. Cut-cell accuracy remains under physical validation.
BounceResult ComputeNoSlipBounce(std::vector<SurfelBoxData> const& local_boxes,
                                 SurfelGatherPlan const& gather_plan,
                                 std::vector<SurfelSample> const& samples,
                                 std::array<double, 3> const& moment_center);

} // namespace lbm3d::ibm

#endif
