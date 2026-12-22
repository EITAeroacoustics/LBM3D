#include <GridQuery.H>
#include "SurfelGpuSampler.H"
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Reduce.H>
#include <AMReX_ParallelDescriptor.H>

#include <cstddef>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

namespace lbm3d::ibm {
namespace {

AMREX_GPU_DEVICE AMREX_FORCE_INLINE double
ReadDensity(amrex::Array4<Population const> const& stored,
            PhysicalPopulationReader const& physical,
            std::array<int, 3> const& cell) noexcept {
  double rho = 0.0;
  for (int q = 0; q < d3q19::ndir; ++q) {
    rho += physical.Read(stored, cell[0], cell[1], cell[2], q);
  }
  return rho;
}

} // namespace

SurfelGpuSampler::SurfelGpuSampler(DistributionFab const& distribution,
                                   std::vector<SurfelRequest> const& requests,
                                   std::span<double const> weights)
    : m_distribution(distribution) {
  static_assert(std::is_trivially_copyable_v<LocalSurfelCell> &&
                std::is_trivially_copyable_v<SurfelSample>);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      requests.size() <= std::size_t(std::numeric_limits<int>::max()),
      "Too many Surfel diagnostic cells for 32-bit GPU request indices.");
  auto const& boxes = distribution.boxArray();
  auto const& mapping = distribution.DistributionMap();
  int const rank = amrex::ParallelDescriptor::MyProc();
  AMREX_ALWAYS_ASSERT(weights.empty() || weights.size() == requests.size());
  // Keep request order for both point samples and volume weights. A local
  // FAB index lets one launch span all the sparse cells on this level.
  std::vector<LocalSurfelCell> local;
  local.reserve(requests.size());
  grid::CellLookup lookup(boxes);
  for (int request = 0; request < requests.size(); ++request) {
    auto const& cell = requests[request].source_cell;
    amrex::IntVect const index(AMREX_D_DECL(cell[0], cell[1], cell[2]));
    int const box_id = lookup.Find(index);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        box_id >= 0 && mapping[box_id] == rank,
        "Surfel sample cell=(" + std::to_string(cell[0]) + "," +
            std::to_string(cell[1]) + "," + std::to_string(cell[2]) +
            ") must belong to one valid box on rank " + std::to_string(rank) +
            "; check the fluid-cell records and "
            "current grid mapping.");
    local.push_back({cell, distribution.localindex(box_id)});
  }
  if (!local.empty()) {
    m_cells.resize(local.size());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, local.begin(), local.end(),
                     m_cells.begin());
  }
  if (!weights.empty()) {
    m_weights.resize(weights.size());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, weights.begin(), weights.end(),
                     m_weights.begin());
  }
}

double SurfelGpuSampler::WeightedDensity(
    PhysicalPopulationReader const& physical) const {
  AMREX_ALWAYS_ASSERT(m_weights.size() == m_cells.size());
  if (m_cells.empty()) {
    return 0.0;
  }
  auto const fields = m_distribution.const_arrays();
  auto const cells = m_cells.data();
  auto const weights = m_weights.data();
  amrex::ReduceOps<amrex::ReduceOpSum> sum;
  amrex::ReduceData<double> data(sum);
  sum.eval(static_cast<int>(m_cells.size()), data,
           [=] AMREX_GPU_DEVICE(int i) noexcept -> amrex::GpuTuple<double> {
             auto const& item = cells[i];
             return {weights[i] *
                     ReadDensity(fields[item.box], physical, item.cell)};
           });
  return amrex::get<0>(data.value());
}

std::vector<SurfelSample> const&
SurfelGpuSampler::SampleMoments(PhysicalPopulationReader const& physical) {
  if (m_cells.empty()) {
    return m_samples;
  }
  m_samples.resize(m_cells.size());
  m_device_samples.resize(m_cells.size());
  auto const fields = m_distribution.const_arrays();
  auto const cells = m_cells.data();
  auto const values = m_device_samples.data();
  amrex::ParallelFor(
      static_cast<int>(m_cells.size()), [=] AMREX_GPU_DEVICE(int i) noexcept {
        auto const& item = cells[i];
        auto const& cell = item.cell;
        auto const moments = physical.ReadMoments(fields[item.box], item.box,
                                                  cell[0], cell[1], cell[2]);
        values[i] = {moments.rho, {moments.ux, moments.uy, moments.uz}};
      });
  amrex::Gpu::copy(amrex::Gpu::deviceToHost, m_device_samples.begin(),
                   m_device_samples.end(), m_samples.begin());
  return m_samples;
}

void SurfelGpuSampler::SampleDensity(PhysicalPopulationReader const& physical,
                                     std::vector<double>& densities) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      densities.size() == m_cells.size(),
      "Surfel density sample count must match its request plan.");
  if (m_cells.empty()) {
    return;
  }
  m_device_densities.resize(m_cells.size());
  auto const fields = m_distribution.const_arrays();
  auto const cells = m_cells.data();
  auto const values = m_device_densities.data();
  amrex::ParallelFor(
      static_cast<int>(m_cells.size()), [=] AMREX_GPU_DEVICE(int i) noexcept {
        auto const& item = cells[i];
        values[i] = ReadDensity(fields[item.box], physical, item.cell);
      });
  amrex::Gpu::copy(amrex::Gpu::deviceToHost, m_device_densities.begin(),
                   m_device_densities.end(), densities.begin());
}

} // namespace lbm3d::ibm
