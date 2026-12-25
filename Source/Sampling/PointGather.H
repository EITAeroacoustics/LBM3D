#ifndef LBM3D_POINT_GATHER_H_
#define LBM3D_POINT_GATHER_H_

#include "SamplePointPlan.H"
#include "SampleStorage.H"

#include <span>

namespace lbm3d::sample_point_detail {

// One writable slot, independently packed in each group's field order.
struct PointTarget {
  amrex::Real* values;
  int count;
  amrex::GpuArray<int, 4> fields;

  AMREX_GPU_DEVICE AMREX_FORCE_INLINE void
  Store(int position, amrex::Real const* moments) const noexcept {
    for (int component = 0; component < count; ++component)
      values[position * count + component] = moments[fields[component]];
  }
};

// Collective on the case communicator. Bind once after scattering, including
// ranks with no cells. Collect completed samples in [slot, local point, field]
// order without changing units. Only root reads CSV rows, before the next
// drain. Invalid ownership is fatal. Calls using the same buffers must be
// serialized.
class PointGather {
public:
  // Consume owned points and scatter counts. Keep root CSV metadata intact.
  void Bind(std::vector<LBM3D const*> const& levels, DistributedPoints& points);
  int LocalCount() const { return static_cast<int>(m_cells.size()); }
  // The caller synchronizes AA producers and completes reads before advancing.
  void Launch(std::vector<LBM3D const*> const& levels, PointTarget first,
              PointTarget second = {}) const;
  // Fields and partial flush widths vary independently between groups.
  struct Drain {
    std::vector<int> counts, offsets;
    int fields = 0, width = 0, extent = 0;
    std::array<double, 4> interpolated{};
  };
  void Collect(Drain& drain, PointBuffers& buffers,
               amrex::Gpu::DeviceVector<amrex::Real> const& device, int slots,
               int fields) const;
  std::span<amrex::Real const> Values(Drain& drain, PointBuffers const& buffers,
                                      int point, int slot) const;

  void AddStorage(SampleStorage& bytes) const {
    bytes.device += CapacityBytes(m_cells, m_slots);
    bytes.host += CapacityBytes(m_rows, m_stencils, m_points, m_batches);
    for (auto const& level : m_batches)
      bytes.host += CapacityBytes(level);
  }

private:
  std::weak_ptr<PointFrame const> m_frame;
  amrex::Gpu::DeviceVector<int> m_slots;
  std::vector<DistributedPoints::Row> m_rows;
  std::vector<LinearStencil> m_stencils;
  std::vector<int> m_points;
  int m_direct_stride = 0;
  std::vector<std::vector<BoxBatch>> m_batches;
  amrex::Gpu::DeviceVector<amrex::Long> m_cells;
};

// Static layout shared across groups and, if still identical, final output.
struct PointPlan {
  std::vector<LBM3D const*> levels;
  PointLocations all_points;
  PointGather gather;
  int point_count = 0;
  int unique_points = 0;
  bool linear = false;
};

} // namespace lbm3d::sample_point_detail

#endif
