#include "SurfelGpuSampler.H"
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_Reduce.H>

#include <cstddef>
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
                                   std::vector<LocalSurfelCell> const& cells,
                                   std::span<double const> weights)
    : m_distribution(distribution) {
  static_assert(std::is_trivially_copyable_v<LocalSurfelCell> &&
                std::is_trivially_copyable_v<WeightedSurfelSample>);
  AMREX_ALWAYS_ASSERT(weights.size() == cells.size());
  m_cells.Upload(cells);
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

std::vector<WeightedSurfelSample> const&
SurfelGpuSampler::SampleMassVelocity(PhysicalPopulationReader const& physical) {
  if (m_cells.empty()) {
    return m_samples;
  }
  m_samples.resize(m_cells.size());
  m_device_samples.resize(m_cells.size());
  auto const fields = m_distribution.const_arrays();
  auto const values = m_device_samples.data();
  auto const weights = m_weights.data();
  m_cells.Submit(
      [=] AMREX_GPU_DEVICE(LocalSurfelCell const& item, int i) noexcept {
        auto const& cell = item.cell;
        auto const moments = physical.ReadMoments(fields[item.box], item.box,
                                                  cell[0], cell[1], cell[2]);
        values[i] = {weights[i] * moments.rho,
                     {moments.ux, moments.uy, moments.uz}};
      });
  amrex::Gpu::copy(amrex::Gpu::deviceToHost, m_device_samples.begin(),
                   m_device_samples.end(), m_samples.begin());
  return m_samples;
}

} // namespace lbm3d::ibm
