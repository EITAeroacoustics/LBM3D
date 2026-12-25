#ifndef LBM3D_IBM_POST_COLLISION_CELL_SAMPLER_H_
#define LBM3D_IBM_POST_COLLISION_CELL_SAMPLER_H_

#include "ReflectedStorage.H"
#include <BoundaryPlan.H>
#include <Distribution.H>
#include <D3Q19.H>

#include <AMReX_GpuContainers.H>

#include <array>
#include <cstddef>
#include <functional>
#include <utility>
#include <vector>

namespace lbm3d {

class PhysicalPopulationReader;

} // namespace lbm3d

namespace lbm3d::ibm {

namespace detail {
struct PostCollisionJob {
  std::array<int, 3> cell;
  int local_box;
  int slot;
  int directions;
};
} // namespace detail

struct PostCollisionCellValues {
  amrex::Real populations[d3q19::ndir];
};

// Cache the current rank's unique valid cells in lexicographic order. Each
// sample decodes one completed AA state, collides all 19 directions on GPU,
// and returns device values in Cells() order on the current stream.
// Sampled cells must have no additional collision source beyond BGK/Guo.
class PostCollisionCellSampler {
public:
  PostCollisionCellSampler(DistributionFab const& distribution,
                           std::vector<std::array<int, 3>> requested_cells);

  std::vector<std::array<int, 3>> const& Cells() const noexcept {
    return m_cells;
  }

  // Slot-based plans never retain cell keys in Cells(). Standalone callers
  // retain Cells() until they explicitly release its ordering metadata.
  std::size_t SampleCount() const noexcept { return m_jobs.size(); }
  void ReleaseCellMetadata() { decltype(m_cells)().swap(m_cells); }

  // For the gather plan, slot -1-i writes consumer[i]. Nonnegative
  // slots address the returned export buffer. Slots are unique per cell.
  // Both outputs stay valid on this stream until the next sample.
  using Values = amrex::Gpu::DeviceVector<PostCollisionCellValues>;
  struct Destination {
    int slot;
    int directions;
    int grid = -1; // Routed grid for local and imported gather requests.
  };
  // Copying the cursor replays the ordered, unique jobs for upload.
  using Next = std::function<std::pair<std::array<int, 3>, Destination>()>;
  PostCollisionCellSampler(DistributionFab const& distribution,
                           std::size_t count, std::size_t exports, Next next);
  Values const& Sample(PhysicalPopulationReader const& physical,
                       amrex::Real tau, Values* consumer = nullptr);

  void AddStorage(detail::ReflectedStorage& bytes) const {
    bytes.host += detail::PayloadBytes(m_cells);
    bytes.device += detail::PayloadBytes(m_jobs, m_device_values);
  }

private:
  void Bind(std::size_t count, std::size_t stored, Next next);
  std::size_t m_required_rows = 0;

  DistributionFab const& m_distribution;
  std::vector<std::array<int, 3>> m_cells;
  lbm3d::detail::BoundaryPlan<detail::PostCollisionJob> m_jobs;
  amrex::Gpu::DeviceVector<PostCollisionCellValues> m_device_values;
};

} // namespace lbm3d::ibm

#endif
