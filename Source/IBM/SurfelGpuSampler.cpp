#include "SurfelGpuSampler.H"
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>

#include <map>
#include <type_traits>
#include <utility>
#include <vector>

namespace lbm3d::ibm {
namespace {

template <bool Forced>
void LaunchSamples(amrex::Array4<Population const> const& stored,
                   PhysicalPopulationReader const& physical, amrex::Real tau,
                   SurfelRequest const* requests, SurfelSample* values,
                   int count) {
  amrex::ParallelFor(count, [=] AMREX_GPU_DEVICE(int index) noexcept {
    auto const& request = requests[index];
    auto const& cell = request.source_cell;
    Moments moments;
    amrex::Real const post = physical.ReadPostCollision<Forced>(
        stored, cell[0], cell[1], cell[2], request.incoming_direction, tau,
        moments);
    values[index] = {post, moments.rho, {moments.ux, moments.uy, moments.uz}};
  });
}

void LaunchMoments(amrex::Array4<Population const> const& stored,
                   PhysicalPopulationReader const& physical,
                   SurfelRequest const* requests, SurfelSample* values,
                   int count) {
  amrex::ParallelFor(count, [=] AMREX_GPU_DEVICE(int index) noexcept {
    auto const& cell = requests[index].source_cell;
    auto const moments =
        physical.ReadMoments(stored, cell[0], cell[1], cell[2]);
    values[index] = {0.0, moments.rho, {moments.ux, moments.uy, moments.uz}};
  });
}

void LaunchDensities(amrex::Array4<Population const> const& stored,
                     PhysicalPopulationReader const& physical,
                     SurfelRequest const* requests, double* densities,
                     int count) {
  amrex::ParallelFor(count, [=] AMREX_GPU_DEVICE(int index) noexcept {
    auto const& cell = requests[index].source_cell;
    amrex::Real rho = 0.0;
    for (int q = 0; q < d3q19::ndir; ++q) {
      rho += physical.Read(stored, cell[0], cell[1], cell[2], q);
    }
    densities[index] = rho;
  });
}

} // namespace

SurfelGpuSampler::SurfelGpuSampler(DistributionFab const& distribution,
                                   std::vector<SurfelRequest> const& requests)
    : m_distribution(distribution) {
  static_assert(std::is_trivially_copyable_v<SurfelRequest> &&
                std::is_trivially_copyable_v<SurfelSample>);
  auto const& boxes = distribution.boxArray();
  auto const& mapping = distribution.DistributionMap();
  int const rank = amrex::ParallelDescriptor::MyProc();
  std::map<int, std::vector<int>> by_box;
  std::vector<std::pair<int, amrex::Box>> intersections;
  for (int request = 0; request < requests.size(); ++request) {
    auto const& cell = requests[request].source_cell;
    amrex::IntVect const index(AMREX_D_DECL(cell[0], cell[1], cell[2]));
    boxes.intersections(amrex::Box(index, index), intersections);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        intersections.size() == 1 &&
            mapping[intersections.front().first] == rank,
        "Surfel sample source must belong to one local valid box.");
    by_box[intersections.front().first].push_back(request);
  }
  m_batches.resize(distribution.IndexArray().size());
  std::vector<SurfelRequest> ordered;
  ordered.reserve(requests.size());
  m_original_positions.reserve(requests.size());
  for (auto const& [box, request_indices] : by_box) {
    m_batches[distribution.localindex(box)] = {
        static_cast<int>(ordered.size()),
        static_cast<int>(request_indices.size())};
    for (int request : request_indices) {
      ordered.push_back(requests[request]);
      m_original_positions.push_back(request);
    }
  }
  m_device_requests.resize(ordered.size());
  if (!ordered.empty()) {
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, ordered.begin(), ordered.end(),
                     m_device_requests.begin());
  }
}

void SurfelGpuSampler::Sample(PhysicalPopulationReader const& physical,
                              amrex::Real tau,
                              std::vector<SurfelSample>& values) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      values.size() == m_original_positions.size(),
      "Surfel GPU sampler output size must match its request plan.");
  m_device_samples.resize(values.size());
  m_host_samples.resize(values.size());
  for (amrex::MFIter mfi(m_distribution, false); mfi.isValid(); ++mfi) {
    BoxBatch const batch = m_batches[m_distribution.localindex(mfi.index())];
    if (batch.count == 0) {
      continue;
    }
    auto const stored = m_distribution[mfi].const_array();
    auto const* requests = m_device_requests.data() + batch.offset;
    auto* samples = m_device_samples.data() + batch.offset;
    if (physical.HasBodyForce()) {
      LaunchSamples<true>(stored, physical, tau, requests, samples,
                          batch.count);
    } else {
      LaunchSamples<false>(stored, physical, tau, requests, samples,
                           batch.count);
    }
  }
  if (!values.empty()) {
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, m_device_samples.begin(),
                     m_device_samples.end(), m_host_samples.begin());
    amrex::Gpu::streamSynchronizeAll();
    for (int index = 0; index < m_original_positions.size(); ++index) {
      values[m_original_positions[index]] = m_host_samples[index];
    }
  }
}

void SurfelGpuSampler::SampleMoments(PhysicalPopulationReader const& physical,
                                     std::vector<SurfelSample>& values) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      values.size() == m_original_positions.size(),
      "Surfel moment sample count must match its request plan.");
  m_device_samples.resize(values.size());
  m_host_samples.resize(values.size());
  for (amrex::MFIter mfi(m_distribution, false); mfi.isValid(); ++mfi) {
    BoxBatch const batch = m_batches[m_distribution.localindex(mfi.index())];
    if (batch.count == 0) {
      continue;
    }
    auto const stored = m_distribution[mfi].const_array();
    LaunchMoments(stored, physical, m_device_requests.data() + batch.offset,
                  m_device_samples.data() + batch.offset, batch.count);
  }
  if (!values.empty()) {
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, m_device_samples.begin(),
                     m_device_samples.end(), m_host_samples.begin());
    amrex::Gpu::streamSynchronizeAll();
    for (int index = 0; index < m_original_positions.size(); ++index) {
      values[m_original_positions[index]] = m_host_samples[index];
    }
  }
}

void SurfelGpuSampler::SampleDensity(PhysicalPopulationReader const& physical,
                                     std::vector<double>& densities) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      densities.size() == m_original_positions.size(),
      "Surfel density sample count must match its request plan.");
  m_device_densities.resize(densities.size());
  m_host_densities.resize(densities.size());
  for (amrex::MFIter mfi(m_distribution, false); mfi.isValid(); ++mfi) {
    BoxBatch const batch = m_batches[m_distribution.localindex(mfi.index())];
    if (batch.count == 0) {
      continue;
    }
    auto const stored = m_distribution[mfi].const_array();
    LaunchDensities(stored, physical, m_device_requests.data() + batch.offset,
                    m_device_densities.data() + batch.offset, batch.count);
  }
  if (!densities.empty()) {
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, m_device_densities.begin(),
                     m_device_densities.end(), m_host_densities.begin());
    amrex::Gpu::streamSynchronizeAll();
    for (int index = 0; index < m_original_positions.size(); ++index) {
      densities[m_original_positions[index]] = m_host_densities[index];
    }
  }
}

} // namespace lbm3d::ibm
