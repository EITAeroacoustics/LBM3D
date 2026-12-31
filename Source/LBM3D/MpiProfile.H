#ifndef LBM3D_MPI_PROFILE_H_
#define LBM3D_MPI_PROFILE_H_

#include <AMReX_Gpu.H>
#if LBM_ENABLE_TEST_HOOKS
#include <AMReX_BoxArray.H>
#endif
#include <AMReX.H>

// Test builds only. One host thread advances one level at a time per rank.
namespace lbm3d::profile {

// A fixed routing table has one fan-out and one largest send per call.
struct RouteMetrics {
  double calls{}, send_peers{}, recv_peers{}, max_bytes{};
  double send_bytes{}, recv_bytes{}, mpi_s{};
};

struct Metrics {
  double steps{}, boxes{}, cells{}, sponge_patch_cells{};
  double level_s{}, halo_calls{}, reverse_calls{}, send_messages{},
      recv_messages{};
  double send_bytes{}, recv_bytes{}, max_send_peers{}, max_recv_peers{};
  double post_recv_s{}, post_send_s{}, wait_recv_s{}, wait_send_s{}, sync_s{};
  double pack_ms{}, unpack_ms{}, local_ms{}, d2h_ms{}, h2d_ms{};
  double remote_collision_ms{}, interior_stream_ms{}, fallback_launch_s{},
      batched_ms{};
  // Corrected AA from collision dispatch through domain boundaries. Counts
  // describe one local plan, except splits which count executed odd steps.
  double corrected_even_s{}, corrected_odd_s{}, corrected_odd_splits{};
  double odd_producer_cells{}, odd_interior_cells{};
  double even_target_slots{}, odd_target_slots{}, even_target_boxes{},
      odd_target_boxes{};
  double half_snapshot_s{}, half_interpolate_s{}, half_return_s{}, full_out_s{},
      full_in_s{};
  double interface_send_bytes{}, interface_recv_bytes{},
      interface_local_bytes{}, interface_messages{}, interface_recv_messages{};
  double parent_send_bytes{}, parent_recv_bytes{}, parent_local_bytes{},
      parent_messages{}, parent_recv_messages{}, shell_updates{};
  double odd_link_updates{}, odd_link_bytes{}, odd_save_ms{}, odd_restore_ms{},
      odd_restore_wait_s{};
  double sample_calls{}, sample_send_peers{}, route_calls{}, route_send_peers{};
  RouteMetrics route_even, route_odd, return_even, return_odd;
  // Identity only, local to this level and profiling window. Never read
  // through these pointers or include them in gathered rows.
  void const* return_even_plan{};
  void const* return_odd_plan{};
  double wall_velocity_calls{}, wall_velocity_send_bytes{},
      wall_velocity_recv_bytes{}, wall_velocity_mpi_s{};
  double wall_pressure_calls{}, wall_pressure_send_bytes{},
      wall_pressure_recv_bytes{}, wall_pressure_mpi_s{};
  double ibm_sample_storage_bytes{};
  double ibm_slot_storage_bytes{};
  double ibm_wait_s{}, interface_wait_s{}, parent_wait_s{};
  double ibm_source_storage_bytes{};
  double half_s{}, full_s{}, restrict_s{}, snapshot_s{};
  double gather_s{}, reflect_s{}, route_s{}, writer_s{}, apply_s{};
  double sample_mpi_s{}, route_mpi_s{}, samples{}, sources{}, routes{};
  double sample_even_send_bytes{};
  double sample_send_bytes{}, sample_recv_bytes{}, route_send_bytes{},
      route_recv_bytes{};
  double sample_d2h_bytes{}, sample_h2d_bytes{}, route_d2h_bytes{},
      route_h2d_bytes{};
};

#if LBM_ENABLE_TEST_HOOKS
extern Metrics* current;
void ReportDevice();
void ReportReflectingWork(amrex::Long cells, amrex::Long groups,
                          int group_size);
void ReportInterface(double dx, amrex::BoxArray const& boxes,
                     amrex::Long local_boxes, double layout_s, double plan_s);
void Begin(int levels);
void Finish(double elapsed);
void CollectStreamTimers();

class LevelScope {
public:
  explicit LevelScope(int level);
  ~LevelScope() { current = m_parent; }

private:
  Metrics* m_parent;
};

template <int scale> class WallTimer {
public:
  explicit WallTimer(double* total)
      : m_total(total), m_start(m_total ? amrex::second() : 0) {}
  explicit WallTimer(double Metrics::* field, bool active = true)
      : WallTimer(current && active ? &(current->*field) : nullptr) {}
  ~WallTimer() {
    if (m_total)
      *m_total += scale * (amrex::second() - m_start);
  }

private:
  double* m_total;
  double m_start;
};

using HostTimer = WallTimer<1>;
#ifndef AMREX_USE_CUDA
// CPU kernels return synchronously. Stream metrics are in milliseconds.
using StreamTimer = WallTimer<1000>;
#else
class StreamTimer {
public:
  explicit StreamTimer(double Metrics::* field, bool active = true);
  ~StreamTimer();

private:
  std::size_t m_slot = 0; // One-based slot in the test-only interval pool.
};
#endif

#else
inline constexpr Metrics* current = nullptr;
inline void CollectStreamTimers() {}
struct LevelScope {
  explicit LevelScope(int) {}
};
struct HostTimer {
  explicit HostTimer(double*) {}
  explicit HostTimer(double Metrics::*, bool = true) {}
};
struct StreamTimer {
  explicit StreamTimer(double Metrics::*, bool = true) {}
};
#endif
} // namespace lbm3d::profile
#endif
