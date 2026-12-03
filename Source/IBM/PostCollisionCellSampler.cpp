#include "PostCollisionCellSampler.H"

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace lbm3d::ibm {
namespace {

template <bool Forced>
void LaunchCells(amrex::Array4<Population const> const& stored,
                 PhysicalPopulationReader const& physical, amrex::Real tau,
                 std::array<int, 3> const* cells,
                 PostCollisionCellValues* values, int count) {
  amrex::ParallelFor(count, [=] AMREX_GPU_DEVICE(int index) noexcept {
    auto const& cell = cells[index];
    physical.ReadPostCollisionCell<Forced>(stored, cell[0], cell[1], cell[2],
                                           tau, values[index].populations);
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

  auto const& boxes = distribution.boxArray();
  auto const& mapping = distribution.DistributionMap();
  int const rank = amrex::ParallelDescriptor::MyProc();
  std::vector<std::vector<std::size_t>> by_box(boxes.size());
  for (std::size_t index = 0; index < m_cells.size(); ++index) {
    auto const& cell = m_cells[index];
    amrex::IntVect const coordinate(AMREX_D_DECL(cell[0], cell[1], cell[2]));
    auto const intersections =
        boxes.intersections(amrex::Box(coordinate, coordinate));
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        intersections.size() == 1 &&
            mapping[intersections.front().first] == rank,
        "Postcollision cell sample must belong to one local valid box.");
    by_box[intersections.front().first].push_back(index);
  }

  m_batches.resize(boxes.size());
  std::vector<std::array<int, 3>> ordered;
  ordered.reserve(m_cells.size());
  m_sorted_positions.reserve(m_cells.size());
  for (std::size_t box = 0; box < boxes.size(); ++box) {
    m_batches[box] = {static_cast<int>(ordered.size()),
                      static_cast<int>(by_box[box].size())};
    for (std::size_t index : by_box[box]) {
      ordered.push_back(m_cells[index]);
      m_sorted_positions.push_back(index);
    }
  }
  m_device_cells.resize(ordered.size());
  m_device_values.resize(ordered.size());
  m_host_values.resize(ordered.size());
  if (!ordered.empty()) {
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, ordered.begin(), ordered.end(),
                     m_device_cells.begin());
  }
}

void PostCollisionCellSampler::Sample(
    PhysicalPopulationReader const& physical, amrex::Real tau,
    std::vector<PostCollisionCellValues>& values) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      values.size() == m_cells.size(),
      "Postcollision output must match the unique sorted cell request list.");
  for (amrex::MFIter mfi(m_distribution, false); mfi.isValid(); ++mfi) {
    BoxBatch const batch = m_batches[mfi.index()];
    if (batch.count == 0) {
      continue;
    }
    auto const stored = m_distribution[mfi].const_array();
    auto const* cells = m_device_cells.data() + batch.offset;
    auto* device_values = m_device_values.data() + batch.offset;
    if (physical.HasBodyForce()) {
      LaunchCells<true>(stored, physical, tau, cells, device_values,
                        batch.count);
    } else {
      LaunchCells<false>(stored, physical, tau, cells, device_values,
                         batch.count);
    }
  }
  if (!values.empty()) {
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, m_device_values.begin(),
                     m_device_values.end(), m_host_values.begin());
    amrex::Gpu::streamSynchronizeAll();
    for (std::size_t index = 0; index < m_sorted_positions.size(); ++index) {
      values[m_sorted_positions[index]] = m_host_values[index];
    }
  }
}

} // namespace lbm3d::ibm
