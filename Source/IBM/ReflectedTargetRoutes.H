#ifndef LBM3D_IBM_REFLECTED_TARGET_ROUTES_H_
#define LBM3D_IBM_REFLECTED_TARGET_ROUTES_H_

#include "ReflectedStorage.H"
#include "ReflectedExchange.H"
#include <PopulationMessages.H>
#include <ReflectedTransportData.H>
#include <AMReX_GpuContainers.H>

#include <cstddef>
#include <vector>

namespace amrex {
class BoxArray;
class DistributionMapping;
class Geometry;
} // namespace amrex

namespace lbm3d::ibm {

// Non-owning view in canonical target order. All pointers must belong to
// the same execution space and remain valid until the masses are consumed.
struct RoutedMassView {
  int const* indices{};
  double const* local{};
  double const* received{};
  std::size_t size{};

  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE double
  operator[](int i) const noexcept {
    int const slot = indices[i];
    return slot >= 0 ? local[slot] : received[-1 - slot];
  }
};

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

  // Same layout and canonical source order, opposite AA phase. Build before
  // the first plan releases its records. Slot ownership can change by phase.
  ReflectedTargetRoutes(ReflectedTargetRoutes const& first,
                        amrex::BoxArray const& boxes,
                        amrex::DistributionMapping const& mapping,
                        amrex::Geometry const& geometry);

  std::vector<ReflectedTargetRoute> const& SourceRoutes() const noexcept {
    return m_source_routes;
  }

  std::vector<ReflectedTargetRoute> const& TargetRoutes() const noexcept {
    return m_target_routes;
  }

  std::size_t TargetCount() const noexcept {
    return m_device_target_sources.size();
  }

  // Retain both Route and RouteDevice after building and verifying the rows.
  void ReleaseRouteRecords();

  // After this phase's volume audit keep SourceRoutes for the GPU order
  // check. Only RouteDevice and TargetCount remain available for targets.
  void ReleaseHostTargets();

  // Release the entire host plan, including the source records.
  void ReleaseHostPlan();

  // Static volume audit and host reference. Runtime masses use RouteDevice.
  std::vector<double> const& Route(double const* source_masses,
                                   std::size_t source_count);

  // Enqueues received masses on the current stream. The returned view is
  // valid until source or this plan's staging buffer is reused.
  [[nodiscard]] RoutedMassView
  RouteDevice(amrex::Gpu::DeviceVector<double> const& source);

  void AddStorage(detail::ReflectedStorage& bytes) const {
    m_exchange.AddStorage(bytes);
    bytes.host +=
        detail::PayloadBytes(m_source_routes, m_target_routes, m_send_indices,
                             m_target_sources, m_target_masses);
    bytes.device +=
        detail::PayloadBytes(m_device_send_indices, m_device_target_sources);
    bytes.device += m_staging.DeviceBytes();
    bytes.pinned += m_staging.PinnedBytes();
  }

private:
  void BindSlots(amrex::BoxArray const& boxes,
                 amrex::DistributionMapping const& mapping,
                 amrex::Geometry const& geometry);
  void ExchangeMasses();
  bool const m_even;
  bool m_host_released = false;
  detail::ReflectedExchange m_exchange;
  amrex::Gpu::DeviceVector<int> m_device_send_indices;
  amrex::Gpu::DeviceVector<int> m_device_target_sources;
  lbm3d::detail::ExchangeStaging<double> m_staging;
  std::vector<ReflectedTargetRoute> m_source_routes;
  std::vector<ReflectedTargetRoute> m_target_routes;
  std::size_t m_source_count{};
  // Host reference only after the device index copies complete.
  std::vector<int> m_send_indices;
  std::vector<int> m_target_sources;
  std::vector<double> m_target_masses;
};

} // namespace lbm3d::ibm

#endif
