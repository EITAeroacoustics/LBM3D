#ifndef LBM3D_IBM_REFLECTED_TARGET_ROUTES_H_
#define LBM3D_IBM_REFLECTED_TARGET_ROUTES_H_

#include <ReflectedTransportData.H>

#include <cstddef>
#include <vector>

namespace amrex {
class BoxArray;
class DistributionMapping;
class Geometry;
} // namespace amrex

namespace lbm3d::ibm {

// Route each aggregated source/q contribution to the owner of its AA output
// slot. Source-route indices match the flattened, sorted transport records.
// The returned order is independent of the current rank mapping.
struct ReflectedTargetRoute {
  case_io::CellIndex source_cell{};
  int incoming_direction = 0;
  case_io::CellIndex target_cell{};
  int outgoing_direction = 0;
  case_io::CellIndex slot_cell{};
  int slot_component = 0;
  int source_route_index = 0;
  int source_rank = 0;
};

class ReflectedTargetRoutes {
public:
  ReflectedTargetRoutes(
      std::vector<case_io::TransportSourceData> const& local_sources,
      amrex::BoxArray const& boxes, amrex::DistributionMapping const& mapping,
      amrex::Geometry const& geometry, bool old_step_even);

  std::vector<ReflectedTargetRoute> const& SourceRoutes() const noexcept {
    return m_source_routes;
  }

  std::vector<ReflectedTargetRoute> const& TargetRoutes() const noexcept {
    return m_target_routes;
  }

  // Route records are needed to build and verify the target rows. The
  // per-step exchange only needs the indices and offsets derived from them.
  void ReleaseRouteRecords();

  // Accept contiguous route masses from either host or pinned host storage.
  std::vector<double> const& Route(double const* source_masses,
                                   std::size_t source_count);

private:
  std::vector<ReflectedTargetRoute> m_source_routes;
  std::vector<ReflectedTargetRoute> m_target_routes;
  std::vector<int> m_local_indices;
  std::vector<int> m_send_indices;
  std::vector<int> m_send_offsets;
  std::vector<int> m_receive_offsets;
  std::vector<int> m_send_counts;
  std::vector<int> m_receive_counts;
  std::vector<int> m_unsorted_to_sorted;
  std::vector<double> m_send_masses;
  std::vector<double> m_receive_masses;
  std::vector<double> m_target_masses;
};

} // namespace lbm3d::ibm

#endif
