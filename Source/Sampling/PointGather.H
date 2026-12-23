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
  std::vector<std::vector<BoxBatch>>
  Bind(std::vector<LBM3D const*> const& levels, DistributedPoints& points,
       std::vector<DeviceCell>& cells);
  void Collect(PointBuffers& buffers,
               amrex::Gpu::DeviceVector<amrex::Real> const& device, int slots,
               int fields);
  std::span<amrex::Real const> Values(PointBuffers const& buffers, int point,
                                      int slot) const;

  void AddStorage(SampleStorage& bytes) const {
    bytes.host += CapacityBytes(m_rows, m_points, m_counts, m_offsets);
  }

private:
  struct Row {
    int owner = -1;
    int local = 0;
  };
  std::vector<Row> m_rows;
  std::vector<int> m_points, m_counts, m_offsets;
  int m_local = 0;
  int m_fields = 0;
};

} // namespace lbm3d::sample_point_detail

#endif
