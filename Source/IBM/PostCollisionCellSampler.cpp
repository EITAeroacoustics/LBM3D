#include "LocalBoxJobs.H"
#include "PostCollisionCellSampler.H"
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cstddef>
#include <string>
#include <type_traits>
#include <utility>

namespace lbm3d::ibm {
namespace {

template <bool Forced, typename Arrays, typename Relaxation>
void LaunchCells(
    Arrays const& arrays, PhysicalPopulationReader const& physical,
    Relaxation relaxation,
    lbm3d::detail::BoundaryPlan<detail::PostCollisionJob> const& jobs,
    PostCollisionCellValues* values, PostCollisionCellValues* consumer) {
  jobs.Submit(
      [=] AMREX_GPU_DEVICE(detail::PostCollisionJob const& job, int) noexcept {
        auto const& cell = job.cell;
        int const slot = job.slot;
        auto& row = slot < 0 ? consumer[-1 - slot] : values[slot];
        physical.ReadPostCollisionCell<Forced>(
            arrays[job.local_box], job.local_box, cell[0], cell[1], cell[2],
            relaxation, row.populations, job.directions);
      });
}

} // namespace

PostCollisionCellSampler::PostCollisionCellSampler(
    DistributionFab const& distribution,
    std::vector<std::array<int, 3>> requested_cells)
    : m_distribution(distribution), m_cells(std::move(requested_cells)) {
  static_assert(std::is_trivially_copyable_v<PostCollisionCellValues>);
  std::sort(m_cells.begin(), m_cells.end());
  m_cells.erase(std::unique(m_cells.begin(), m_cells.end()), m_cells.end());
  Bind(nullptr, m_cells.size());
}

PostCollisionCellSampler::PostCollisionCellSampler(
    DistributionFab const& distribution, Slots const& slots,
    std::size_t exports)
    : m_distribution(distribution) {
  m_cells.reserve(slots.size());
  for (auto const& [cell, destination] : slots) {
    auto const slot = destination.slot;
    AMREX_ALWAYS_ASSERT(destination.directions != 0);
    m_cells.push_back(cell);
    if (slot < 0)
      m_required_rows = std::max(m_required_rows, std::size_t(-1 - slot) + 1);
    else
      AMREX_ALWAYS_ASSERT(std::size_t(slot) < exports);
  }
  Bind(&slots, exports);
}

void PostCollisionCellSampler::Bind(Slots const* slots, std::size_t stored) {
  detail::LocalBoxJobs order(m_distribution, m_cells.size());
  for (auto const& cell : m_cells) {
    bool const local = order.Add(cell);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        local, "Postcollision sample cell=(" + std::to_string(cell[0]) + "," +
                   std::to_string(cell[1]) + "," + std::to_string(cell[2]) +
                   ") must belong to one valid box on rank " +
                   std::to_string(amrex::ParallelDescriptor::MyProc()) +
                   "; check the current grid mapping and "
                   "transport requests.");
  }
  // Upload visits inputs in the same order as the sorted slot map.
  Slots::const_iterator next;
  if (slots)
    next = slots->begin();
  order.Upload(m_jobs, [&](auto& job, std::size_t index, int local) {
    auto const& cell = m_cells[index];
    AMREX_ALWAYS_ASSERT(!slots ||
                        (next != slots->end() && next->first == cell));
    auto const dest =
        slots ? (next++)->second
              : Destination{static_cast<int>(index), (1 << d3q19::ndir) - 1};
    job = {cell, local, dest.slot, dest.directions};
  });
  m_device_values.resize(stored);
}

amrex::Gpu::DeviceVector<PostCollisionCellValues> const&
PostCollisionCellSampler::Sample(PhysicalPopulationReader const& physical,
                                 amrex::Real tau, Values* output) {
  AMREX_ALWAYS_ASSERT(!m_required_rows ||
                      (output && output->size() >= m_required_rows));
  auto* consumer = output ? output->data() : nullptr;
  if (!m_jobs.empty()) {
    auto const arrays = m_distribution.const_arrays();
    auto* device_values = m_device_values.data();
    physical.WithRelaxation(tau, [&](auto relaxation) {
      if (physical.HasBodyForce()) {
        LaunchCells<true>(arrays, physical, relaxation, m_jobs, device_values,
                          consumer);
      } else {
        LaunchCells<false>(arrays, physical, relaxation, m_jobs, device_values,
                           consumer);
      }
    });
  }
  return m_device_values;
}

} // namespace lbm3d::ibm
