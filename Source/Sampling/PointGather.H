#ifndef LBM3D_POINT_GATHER_H_
#define LBM3D_POINT_GATHER_H_

#include "SamplePointPlan.H"
#include "SampleStorage.H"

#include <span>
#include <string>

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
  int LocalCount() const { return m_layout.LocalCount(); }
  // The caller synchronizes AA producers and completes reads before advancing.
  void Launch(std::vector<LBM3D const*> const& levels, PointTarget first,
              PointTarget second = {}) const;
  // Fields and partial flush widths vary independently between groups.
  struct Drain {
    std::vector<int> counts, offsets;
    int fields = 0, width = 0, extent = 0;
    std::array<double, 4> interpolated{};
    int invalid_column = -1;
    std::string failure;
    // All ranks agree once, before accepting the written prefix.
    void Check(std::string const& path) const;
  };
  void Collect(Drain& drain, PointBuffers& buffers,
               amrex::Gpu::DeviceVector<amrex::Real> const& device, int slots,
               int fields) const;
  // An empty row signals the first invalid requested field on the writer.
  std::span<amrex::Real const> Values(Drain& drain, PointBuffers const& buffers,
                                      int point, int slot,
                                      amrex::GpuArray<int, 4> const& fields,
                                      int step,
                                      std::size_t point_offset = 0) const;

  void AddStorage(SampleStorage& bytes) const {
    m_layout.AddStorage(bytes);
    bytes.device += CapacityBytes(m_slots);
    bytes.host += CapacityBytes(m_rows, m_stencils, m_points);
  }

private:
  std::weak_ptr<PointFrame const> m_frame;
  amrex::Gpu::DeviceVector<int> m_slots;
  std::vector<DistributedPoints::Row> m_rows;
  std::vector<LinearStencil> m_stencils;
  std::vector<int> m_points;
  int m_direct_stride = 0;
  PointReadLayout m_layout;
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
