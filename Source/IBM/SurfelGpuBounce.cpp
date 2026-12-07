#include "SurfelGpuBounce.H"

#include <D3Q19.H>

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>

namespace lbm3d::ibm {

namespace {

constexpr int load_chunk_size = 32;

} // namespace

SurfelGpuBounce::SurfelGpuBounce(std::vector<SurfelBoxData> const& boxes,
                                 std::array<double, 3> const& moment_center,
                                 bool collect_loads)
    : m_load_buffers_allocated(collect_loads), m_collect_loads(collect_loads) {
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
           double(d3q19::weight_numerators[outgoing]) /
               double(d3q19::weight_denominator),
           {direction.centroid[0] - moment_center[0],
            direction.centroid[1] - moment_center[1],
            direction.centroid[2] - moment_center[2]}});
      for (auto const& support : direction.supports) {
        volumes.push_back(support.volume);
        m_result.contributions.push_back(
            {direction.triangle_id, direction.surfel_cell, support.source_cell,
             q, outgoing, 0.0});
      }
    }
  }
  m_jobs.resize(jobs.size());
  m_volumes.resize(volumes.size());
  m_samples.resize(volumes.size());
  m_masses.resize(volumes.size());
  if (m_load_buffers_allocated) {
    m_incoming.resize(jobs.size());
    m_outgoing.resize(jobs.size());
    m_load_partials.resize((jobs.size() + load_chunk_size - 1) /
                           load_chunk_size);
    m_loads.resize(9);
    m_host_loads.resize(9);
  }
  m_host_masses.resize(volumes.size());
  if (!jobs.empty()) {
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, jobs.begin(), jobs.end(),
                     m_jobs.begin());
  }
  if (!volumes.empty()) {
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, volumes.begin(), volumes.end(),
                     m_volumes.begin());
  }
}

void SurfelGpuBounce::SetCollectLoads(bool collect_loads) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !collect_loads || m_load_buffers_allocated,
      "Surfel load buffers were not allocated at construction.");
  m_collect_loads = collect_loads;
}

BounceResult const&
SurfelGpuBounce::Compute(std::vector<SurfelSample> const& samples) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      samples.size() == m_result.contributions.size(),
      "Surfel GPU bounce samples differ from the contribution plan.");
  m_result.body_impulse = {};
  m_result.body_torque_impulse = {};
  m_result.incoming_mass = 0.0;
  m_result.outgoing_mass = 0.0;
  m_result.maximum_direction_mass_residual = 0.0;
  if (samples.empty()) {
    return m_result;
  }
  amrex::Gpu::copy(amrex::Gpu::hostToDevice, samples.begin(), samples.end(),
                   m_samples.begin());
  auto const* jobs = m_jobs.data();
  auto const* volumes = m_volumes.data();
  auto const* sample_values = m_samples.data();
  auto* masses = m_masses.data();
  auto* incoming = m_incoming.data();
  auto* outgoing = m_outgoing.data();
  bool const collect_loads = m_collect_loads;
  int const direction_count = m_jobs.size();
  amrex::ParallelFor(direction_count, [=] AMREX_GPU_DEVICE(int index) noexcept {
    auto const& job = jobs[index];
    auto const bounce = ScatterDirection(
        job.support_count, job.outgoing_velocity[0], job.outgoing_velocity[1],
        job.outgoing_velocity[2], job.weight, volumes + job.first_support,
        sample_values + job.first_support, masses + job.first_support);
    if (collect_loads) {
      incoming[index] = bounce.incoming_mass;
      outgoing[index] = bounce.outgoing_mass;
    }
  });
  if (collect_loads) {
    auto* partials = m_load_partials.data();
    int const chunk_count = m_load_partials.size();
    amrex::ParallelFor(chunk_count, [=] AMREX_GPU_DEVICE(int chunk) noexcept {
      SurfelLoadPartial partial{};
      int const first = chunk * load_chunk_size;
      int const end = first + load_chunk_size < direction_count
                          ? first + load_chunk_size
                          : direction_count;
      for (int index = first; index < end; ++index) {
        auto const& job = jobs[index];
        double const impulse[3]{
            2.0 * incoming[index] * job.incoming_velocity[0],
            2.0 * incoming[index] * job.incoming_velocity[1],
            2.0 * incoming[index] * job.incoming_velocity[2]};
        for (int axis = 0; axis < 3; ++axis) {
          partial.force[axis] += impulse[axis];
        }
        partial.torque[0] +=
            job.radius[1] * impulse[2] - job.radius[2] * impulse[1];
        partial.torque[1] +=
            job.radius[2] * impulse[0] - job.radius[0] * impulse[2];
        partial.torque[2] +=
            job.radius[0] * impulse[1] - job.radius[1] * impulse[0];
        partial.incoming_mass += incoming[index];
        partial.outgoing_mass += outgoing[index];
        double const residual = outgoing[index] - incoming[index];
        double const magnitude = residual < 0.0 ? -residual : residual;
        partial.maximum_residual = magnitude > partial.maximum_residual
                                       ? magnitude
                                       : partial.maximum_residual;
      }
      partials[chunk] = partial;
    });
    auto* loads = m_loads.data();
    amrex::ParallelFor(1, [=] AMREX_GPU_DEVICE(int) noexcept {
      double force[3]{};
      double torque[3]{};
      double incoming_mass = 0.0;
      double outgoing_mass = 0.0;
      double maximum_residual = 0.0;
      for (int chunk = 0; chunk < chunk_count; ++chunk) {
        auto const& partial = partials[chunk];
        for (int axis = 0; axis < 3; ++axis) {
          force[axis] += partial.force[axis];
          torque[axis] += partial.torque[axis];
        }
        incoming_mass += partial.incoming_mass;
        outgoing_mass += partial.outgoing_mass;
        double const magnitude = partial.maximum_residual;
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
  }
  amrex::Gpu::copy(amrex::Gpu::deviceToHost, m_masses.begin(), m_masses.end(),
                   m_host_masses.begin());
  if (collect_loads) {
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, m_loads.begin(), m_loads.end(),
                     m_host_loads.begin());
  }
  amrex::Gpu::streamSynchronizeAll();
  for (int index = 0; index < m_result.contributions.size(); ++index) {
    m_result.contributions[index].mass = m_host_masses[index];
  }
  if (collect_loads) {
    for (int axis = 0; axis < 3; ++axis) {
      m_result.body_impulse[axis] = m_host_loads[axis];
      m_result.body_torque_impulse[axis] = m_host_loads[3 + axis];
    }
    m_result.incoming_mass = m_host_loads[6];
    m_result.outgoing_mass = m_host_loads[7];
    m_result.maximum_direction_mass_residual = m_host_loads[8];
  }
  return m_result;
}

} // namespace lbm3d::ibm
