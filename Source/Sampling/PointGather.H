#ifndef LBM3D_POINT_GATHER_H_
#define LBM3D_POINT_GATHER_H_

#include "SamplePointPlan.H"
#include "SampleStorage.H"

#include <span>

namespace lbm3d::sample_point_detail {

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
  void Launch(std::vector<LBM3D const*> const& levels,
              amrex::Gpu::DeviceVector<amrex::Real>& device, int slot,
              int field_count, amrex::GpuArray<int, 4> fields) const;
  void Collect(PointBuffers& buffers,
               amrex::Gpu::DeviceVector<amrex::Real> const& device, int slots,
               int fields);
  std::span<amrex::Real const> Values(PointBuffers const& buffers, int point,
                                      int slot) const;

  void AddStorage(SampleStorage& bytes) const {
    bytes.device += CapacityBytes(m_cells);
    bytes.host +=
        CapacityBytes(m_rows, m_points, m_counts, m_offsets, m_batches);
    for (auto const& level : m_batches)
      bytes.host += CapacityBytes(level);
  }

private:
  struct Row {
    int owner = -1;
    int local = 0;
  };
  std::vector<Row> m_rows;
  std::vector<int> m_points, m_counts, m_offsets;
  std::vector<std::vector<BoxBatch>> m_batches;
  amrex::Gpu::DeviceVector<amrex::Long> m_cells;
  int m_fields = 0, m_width = 0, m_extent = 0;
};

} // namespace lbm3d::sample_point_detail

#endif
