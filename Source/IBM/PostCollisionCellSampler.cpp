#include "PostCollisionCellSampler.H"
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <map>
#include <string>
#include <type_traits>
#include <utility>

namespace lbm3d::ibm {
namespace {

template <bool Forced, typename Arrays>
void LaunchCells(Arrays const& arrays, PhysicalPopulationReader const& physical,
                 amrex::Real tau, std::array<int, 3> const* cells,
                 int const* local_boxes, PostCollisionCellValues* values,
                 int count) {
  amrex::ParallelFor(count, [=] AMREX_GPU_DEVICE(int index) noexcept {
    auto const& cell = cells[index];
    physical.ReadPostCollisionCell<Forced>(arrays[local_boxes[index]], cell[0],
                                           cell[1], cell[2], tau,
                                           values[index].populations);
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
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_cells.size() <= std::size_t(std::numeric_limits<int>::max()),
      "Too many postcollision sample cells for 32-bit GPU indices.");

  auto const& boxes = distribution.boxArray();
  auto const& mapping = distribution.DistributionMap();
  int const rank = amrex::ParallelDescriptor::MyProc();
  std::map<int, std::vector<std::size_t>> by_box;
  for (std::size_t index = 0; index < m_cells.size(); ++index) {
    auto const& cell = m_cells[index];
    amrex::IntVect const coordinate(AMREX_D_DECL(cell[0], cell[1], cell[2]));
    auto const intersections =
        boxes.intersections(amrex::Box(coordinate, coordinate));
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        intersections.size() == 1 &&
            mapping[intersections.front().first] == rank,
        "Postcollision sample cell=(" + std::to_string(cell[0]) + "," +
            std::to_string(cell[1]) + "," + std::to_string(cell[2]) +
            ") must belong to one valid box on rank " + std::to_string(rank) +
            "; check the current grid mapping and "
            "transport requests.");
    by_box[intersections.front().first].push_back(index);
  }

  std::vector<std::array<int, 3>> ordered;
  std::vector<int> ordered_local_boxes;
  ordered.reserve(m_cells.size());
  ordered_local_boxes.reserve(m_cells.size());
  m_sorted_positions.reserve(m_cells.size());
  for (auto const& [box, cell_indices] : by_box) {
    int const local_box = distribution.localindex(box);
    for (std::size_t index : cell_indices) {
      ordered.push_back(m_cells[index]);
      ordered_local_boxes.push_back(local_box);
      m_sorted_positions.push_back(index);
    }
  }
  m_device_cells.resize(ordered.size());
  m_device_local_boxes.resize(ordered.size());
  m_device_values.resize(ordered.size());
  m_host_values.resize(ordered.size());
  if (!ordered.empty()) {
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, ordered.begin(), ordered.end(),
                     m_device_cells.begin());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, ordered_local_boxes.begin(),
                     ordered_local_boxes.end(), m_device_local_boxes.begin());
  }
}

void PostCollisionCellSampler::Sample(
    PhysicalPopulationReader const& physical, amrex::Real tau,
    std::vector<PostCollisionCellValues>& values) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      values.size() == m_cells.size(),
      "Postcollision output must match the unique sorted cell request list.");
  if (!values.empty()) {
    auto const arrays = m_distribution.const_arrays();
    auto const* cells = m_device_cells.data();
    auto const* local_boxes = m_device_local_boxes.data();
    auto* device_values = m_device_values.data();
    int const count = static_cast<int>(values.size());
    if (physical.HasBodyForce()) {
      LaunchCells<true>(arrays, physical, tau, cells, local_boxes,
                        device_values, count);
    } else {
      LaunchCells<false>(arrays, physical, tau, cells, local_boxes,
                         device_values, count);
    }
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, m_device_values.begin(),
                     m_device_values.end(), m_host_values.begin());
    amrex::Gpu::streamSynchronizeAll();
    for (std::size_t index = 0; index < m_sorted_positions.size(); ++index) {
      values[m_sorted_positions[index]] = m_host_values[index];
    }
  }
}

} // namespace lbm3d::ibm
