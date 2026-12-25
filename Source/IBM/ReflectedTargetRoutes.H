#ifndef LBM3D_IBM_REFLECTED_TARGET_ROUTES_H_
#define LBM3D_IBM_REFLECTED_TARGET_ROUTES_H_

#include "ReflectedStorage.H"
#include "ReflectedExchange.H"
#include <BoundaryPlan.H>
#include <PopulationMessages.H>
#include <ReflectedTransportData.H>
#include <AMReX_GpuContainers.H>

#include <cstddef>
#include <span>
#include <vector>

namespace amrex {
class BoxArray;
class DistributionMapping;
class Geometry;
} // namespace amrex

namespace lbm3d::case_io {
struct EbBlock;
}

namespace lbm3d::ibm {

struct ReflectedRowCandidate;

namespace detail {
// The correction owns these records. Keep every path and preserve the
// accumulation order of equal targets through the volume audit and limiting.
void OrderReflectedSources(std::vector<case_io::TransportSourceData>& sources);

// Borrow the checked records and their layout only during static setup.
// Both route and row construction use this exact source/owner pairing.
struct LocalReflectedSources {
  LocalReflectedSources(
      std::vector<case_io::TransportSourceData> const& sources,
      amrex::BoxArray const& boxes, amrex::DistributionMapping const& mapping);

  // Consume the EB blocks into caller-owned storage while their grid hints
  // are still available. Standalone callers use the flat constructor above.
  LocalReflectedSources(std::vector<case_io::EbBlock>&& blocks,
                        std::vector<case_io::TransportSourceData>& sources,
                        std::vector<case_io::GradientStencilData>& gradients,
                        amrex::BoxArray const& boxes,
                        amrex::DistributionMapping const& mapping,
                        amrex::Geometry const& geometry);

  std::vector<case_io::TransportSourceData> const& records;
  amrex::BoxArray const& boxes;
  amrex::DistributionMapping const& mapping;
  // Only the EB constructor sorts both the records and their path lists.
  bool const ordered = false;
  std::size_t path_count = 0;

private:
  void CountPaths(std::size_t count);
};
} // namespace detail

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

// Resolve a physical row against the old AA phase. A missing predecessor
// is filtered by row discovery but is an error for an explicit route.
bool ReflectedSlot(case_io::CellIndex const& target, int q,
                   amrex::Geometry const& geometry, bool even,
                   case_io::CellIndex& cell, int& component);

class ReflectedTargetRoutes {
public:
  using Staging = lbm3d::detail::ExchangeStaging<double>;
  // A supplied workspace must outlive all plans using it. Serialize calls
  // through consumption of the returned masses, including device reads.
  ReflectedTargetRoutes(
      std::vector<case_io::TransportSourceData> const& local_sources,
      amrex::BoxArray const& boxes, amrex::DistributionMapping const& mapping,
      amrex::Geometry const& geometry, bool old_step_even,
      Staging* workspace = nullptr);

  // Ordered EB sources can emit audit volumes alongside the canonical keys.
  ReflectedTargetRoutes(detail::LocalReflectedSources const& local,
                        amrex::Geometry const& geometry, bool old_step_even,
                        Staging* workspace = nullptr,
                        std::vector<double>* volumes = nullptr,
                        std::span<ReflectedRowCandidate const> candidates = {});

  // Same layout and canonical source order, opposite AA phase. Build before
  // the first plan releases its records. Slot ownership can change by phase.
  ReflectedTargetRoutes(ReflectedTargetRoutes const& first,
                        amrex::BoxArray const& boxes,
                        amrex::DistributionMapping const& mapping,
                        amrex::Geometry const& geometry);

  // Transfer canonical records after the first host audit. Its device
  // routing plan remains valid and shares only the caller's workspace.
  ReflectedTargetRoutes(ReflectedTargetRoutes& audited,
                        amrex::BoxArray const& boxes,
                        amrex::DistributionMapping const& mapping,
                        amrex::Geometry const& geometry, Staging& workspace,
                        std::span<ReflectedRowCandidate const> candidates = {});

  std::vector<ReflectedTargetRoute> const& SourceRoutes() const noexcept {
    return m_source_routes;
  }

  // Read in target order only until this phase releases its records or
  // host indices. The device plan and host reference can outlive the records.
  struct TargetView {
    ReflectedTargetRoutes const& plan;

    std::size_t size() const noexcept {
      if (plan.m_source_routes.empty() && plan.m_received_routes.empty())
        return 0;
      return plan.m_target_sources.size();
    }
    bool empty() const noexcept { return size() == 0; }
    ReflectedTargetRoute const& operator[](std::size_t i) const noexcept {
      return plan.RecordAt(plan.m_target_sources[i]);
    }
  };

  TargetView TargetRoutes() const noexcept { return {*this}; }

  std::size_t TargetCount() const noexcept {
    return m_device_target_sources.size();
  }

  // Drop source and target records without changing routing availability.
  // Host routing lasts until ReleaseHostTargets. RouteDevice stays valid.
  void ReleaseRouteRecords();

  // Disable host routing after the volume audit. Keep SourceRoutes for
  // the GPU order check until ReleaseRouteRecords.
  void ReleaseHostTargets();

  // Static audit in target order. Consume before reusing the source or the
  // shared staging buffer, and before ReleaseHostTargets drops the indices.
  [[nodiscard]] RoutedMassView RouteHost(double const* source_masses,
                                         std::size_t source_count);

  // Materialize a contiguous result only for the standalone host reference.
  std::vector<double> const& Route(double const* source_masses,
                                   std::size_t source_count);

  // Enqueues received masses on the current stream. The returned view is
  // valid until source or this plan's staging buffer is reused.
  [[nodiscard]] RoutedMassView
  RouteDevice(amrex::Gpu::DeviceVector<double> const& source);

  void AddStorage(detail::ReflectedStorage& bytes) const {
    m_exchange.AddStorage(bytes);
    bytes.host +=
        detail::PayloadBytes(m_source_routes, m_received_routes, m_send_indices,
                             m_target_sources, m_target_masses);
    bytes.device +=
        detail::PayloadBytes(m_device_send_indices, m_device_target_sources);
    bytes.device += m_staging.DeviceBytes();
    bytes.pinned += m_staging.PinnedBytes();
  }

private:
  void BindSlots(amrex::BoxArray const& boxes,
                 amrex::DistributionMapping const& mapping,
                 amrex::Geometry const& geometry,
                 std::span<ReflectedRowCandidate const> candidates = {});
  // Same signed source indices as RoutedMassView, before and after sorting.
  ReflectedTargetRoute const& RecordAt(int index) const noexcept {
    return index >= 0 ? m_source_routes[index] : m_received_routes[-1 - index];
  }
  void ExchangeMasses();
  bool const m_even;
  bool m_host_released = false;
  detail::ReflectedExchange m_exchange;
  lbm3d::detail::BoundaryPlan<int> m_device_send_indices;
  amrex::Gpu::DeviceVector<int> m_device_target_sources;
  Staging m_staging;
  Staging* m_workspace = nullptr;
  Staging& Workspace() { return m_workspace ? *m_workspace : m_staging; }
  std::size_t m_receive_count{};
  std::vector<ReflectedTargetRoute> m_source_routes;
  std::vector<ReflectedTargetRoute> m_received_routes;
  std::size_t m_source_count{};
  // Host reference only after the device index copies complete.
  std::vector<int> m_send_indices;
  std::vector<int> m_target_sources;
  std::vector<double> m_target_masses;
};

} // namespace lbm3d::ibm

#endif
