#include "SurfelGpuBounce.H"

#include <D3Q19.H>

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>

namespace lbm3d::ibm {

SurfelGpuBounce::SurfelGpuBounce(std::vector<SurfelBoxData> const& boxes,
                                 std::array<double, 3> const& moment_center) {
  std::vector<DirectionJob> jobs;
  std::vector<double> volumes;
  for (auto const& box : boxes) {
    for (auto const& direction : box.directions) {
      int const q = direction.incoming_direction;
      int const outgoing = d3q19::opposite[q];
      jobs.push_back(
          {static_cast<int>(volumes.size()),
           static_cast<int>(direction.supports.size()),
           {d3q19::cx[q], d3q19::cy[q], d3q19::cz[q]},
           {d3q19::cx[outgoing], d3q19::cy[outgoing], d3q19::cz[outgoing]},
           double(d3q19::weight_numerators[outgoing]) / 36.0,
           {direction.centroid[0] - moment_center[0],
            direction.centroid[1] - moment_center[1],
            direction.centroid[2] - moment_center[2]}});
      for (auto const& support : direction.supports) {
        volumes.push_back(support.volume);
        m_contributions.push_back({direction.triangle_id, direction.surfel_cell,
                                   support.source_cell, q, outgoing, 0.0});
      }
    }
  }
  m_jobs.resize(jobs.size());
  m_volumes.resize(volumes.size());
  m_samples.resize(volumes.size());
  m_masses.resize(volumes.size());
  m_incoming.resize(jobs.size());
  m_outgoing.resize(jobs.size());
  m_loads.resize(9);
  m_host_masses.resize(volumes.size());
  m_host_loads.resize(9);
  if (!jobs.empty()) {
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, jobs.begin(), jobs.end(),
                     m_jobs.begin());
  }
  if (!volumes.empty()) {
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, volumes.begin(), volumes.end(),
                     m_volumes.begin());
  }
}

BounceResult
SurfelGpuBounce::Compute(std::vector<SurfelSample> const& samples) {
  AMREX_ALWAYS_ASSERT(samples.size() == m_contributions.size());
  BounceResult result;
  result.contributions = m_contributions;
  if (samples.empty()) {
    return result;
  }
  amrex::Gpu::copy(amrex::Gpu::hostToDevice, samples.begin(), samples.end(),
                   m_samples.begin());
  auto const* jobs = m_jobs.data();
  auto const* volumes = m_volumes.data();
  auto const* sample_values = m_samples.data();
  auto* masses = m_masses.data();
  auto* incoming = m_incoming.data();
  auto* outgoing = m_outgoing.data();
  int const direction_count = m_jobs.size();
  amrex::ParallelFor(direction_count, [=] AMREX_GPU_DEVICE(int index) noexcept {
    auto const& job = jobs[index];
    auto const bounce = ScatterDirection(
        job.support_count, job.outgoing_velocity[0], job.outgoing_velocity[1],
        job.outgoing_velocity[2], job.weight, volumes + job.first_support,
        sample_values + job.first_support, masses + job.first_support);
    incoming[index] = bounce.incoming_mass;
    outgoing[index] = bounce.outgoing_mass;
  });
  auto* loads = m_loads.data();
  amrex::ParallelFor(1, [=] AMREX_GPU_DEVICE(int) noexcept {
    double force[3]{};
    double torque[3]{};
    double incoming_mass = 0.0;
    double outgoing_mass = 0.0;
    double maximum_residual = 0.0;
    for (int index = 0; index < direction_count; ++index) {
      auto const& job = jobs[index];
      double const impulse[3]{2.0 * incoming[index] * job.incoming_velocity[0],
                              2.0 * incoming[index] * job.incoming_velocity[1],
                              2.0 * incoming[index] * job.incoming_velocity[2]};
      for (int axis = 0; axis < 3; ++axis) {
        force[axis] += impulse[axis];
      }
      torque[0] += job.radius[1] * impulse[2] - job.radius[2] * impulse[1];
      torque[1] += job.radius[2] * impulse[0] - job.radius[0] * impulse[2];
      torque[2] += job.radius[0] * impulse[1] - job.radius[1] * impulse[0];
      incoming_mass += incoming[index];
      outgoing_mass += outgoing[index];
      double const residual = outgoing[index] - incoming[index];
      double const magnitude = residual < 0.0 ? -residual : residual;
      maximum_residual =
          magnitude > maximum_residual ? magnitude : maximum_residual;
    }
    for (int axis = 0; axis < 3; ++axis) {
      loads[axis] = force[axis];
      loads[3 + axis] = torque[axis];
    }
    loads[6] = incoming_mass;
    loads[7] = outgoing_mass;
    loads[8] = maximum_residual;
  });
  amrex::Gpu::copy(amrex::Gpu::deviceToHost, m_masses.begin(), m_masses.end(),
                   m_host_masses.begin());
  amrex::Gpu::copy(amrex::Gpu::deviceToHost, m_loads.begin(), m_loads.end(),
                   m_host_loads.begin());
  amrex::Gpu::streamSynchronizeAll();
  for (int index = 0; index < result.contributions.size(); ++index) {
    result.contributions[index].mass = m_host_masses[index];
  }
  for (int axis = 0; axis < 3; ++axis) {
    result.body_impulse[axis] = m_host_loads[axis];
    result.body_torque_impulse[axis] = m_host_loads[3 + axis];
  }
  result.incoming_mass = m_host_loads[6];
  result.outgoing_mass = m_host_loads[7];
  result.maximum_direction_mass_residual = m_host_loads[8];
  return result;
}

} // namespace lbm3d::ibm
