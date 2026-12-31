#include "MpiProfile.H"
#include "DeviceTelemetry.H"

#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_ParmParse.H>
#include <AMReX_BaseFab.H>
#include <mpi.h>
#include <sys/resource.h>

#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace lbm3d::profile {

Metrics* current = nullptr;

void ReportReflectingWork(amrex::Long cells, amrex::Long groups,
                          int group_size) {
  bool timing = false;
  amrex::ParmParse("lbm3d").query("timing", timing);
  if (timing)
    amrex::AllPrint() << "LBM_REFLECTING_PLAN rank="
                      << amrex::ParallelDescriptor::MyProc()
                      << " cells=" << cells << " groups=" << groups
                      << " group_size=" << group_size << '\n';
}

void ReportInterface(double dx, amrex::BoxArray const& boxes,
                     amrex::Long local_boxes, double layout_s, double plan_s) {
  bool enabled = false;
  amrex::ParmParse("lbm3d").query("mpi_profile", enabled);
  if (enabled)
    amrex::AllPrint() << "LBM_INTERFACE_PLAN rank="
                      << amrex::ParallelDescriptor::MyProc()
                      << " parent_dx=" << dx << " boxes=" << boxes.size()
                      << " cells=" << boxes.numPts()
                      << " local_boxes=" << local_boxes
                      << " layout_s=" << layout_s << " plan_s=" << plan_s
                      << '\n';
}

namespace {
std::vector<Metrics> rows;
#ifdef AMREX_USE_CUDA
struct Interval {
  cudaEvent_t start{}, stop{};
  amrex::gpuStream_t stream{};
  double* total{};
};
std::vector<Interval> intervals;
std::size_t used = 0;
#endif

template <class Row, class Value = double> struct Column {
  char const* name;
  Value Row::* field;
};
constexpr Column<Metrics> columns[] = {
    {"steps", &Metrics::steps},
    {"boxes", &Metrics::boxes},
    {"cells", &Metrics::cells},
    {"sponge_patch_cells", &Metrics::sponge_patch_cells},
    {"level_s", &Metrics::level_s},
    {"halo_calls", &Metrics::halo_calls},
    {"reverse_calls", &Metrics::reverse_calls},
    {"send_messages", &Metrics::send_messages},
    {"recv_messages", &Metrics::recv_messages},
    {"send_bytes", &Metrics::send_bytes},
    {"recv_bytes", &Metrics::recv_bytes},
    {"max_send_peers", &Metrics::max_send_peers},
    {"max_recv_peers", &Metrics::max_recv_peers},
    {"post_recv_s", &Metrics::post_recv_s},
    {"post_send_s", &Metrics::post_send_s},
    {"wait_recv_s", &Metrics::wait_recv_s},
    {"wait_send_s", &Metrics::wait_send_s},
    {"sync_s", &Metrics::sync_s},
    {"pack_ms", &Metrics::pack_ms},
    {"unpack_ms", &Metrics::unpack_ms},
    {"local_ms", &Metrics::local_ms},
    {"d2h_ms", &Metrics::d2h_ms},
    {"h2d_ms", &Metrics::h2d_ms},
    {"remote_collision_ms", &Metrics::remote_collision_ms},
    {"interior_stream_ms", &Metrics::interior_stream_ms},
    {"fallback_launch_s", &Metrics::fallback_launch_s},
    {"batched_ms", &Metrics::batched_ms},
    {"corrected_even_s", &Metrics::corrected_even_s},
    {"corrected_odd_s", &Metrics::corrected_odd_s},
    {"corrected_odd_splits", &Metrics::corrected_odd_splits},
    {"odd_producer_cells", &Metrics::odd_producer_cells},
    {"odd_interior_cells", &Metrics::odd_interior_cells},
    {"even_target_slots", &Metrics::even_target_slots},
    {"odd_target_slots", &Metrics::odd_target_slots},
    {"even_target_boxes", &Metrics::even_target_boxes},
    {"odd_target_boxes", &Metrics::odd_target_boxes},
    {"half_snapshot_s", &Metrics::half_snapshot_s},
    {"half_interpolate_s", &Metrics::half_interpolate_s},
    {"half_return_s", &Metrics::half_return_s},
    {"full_out_s", &Metrics::full_out_s},
    {"full_in_s", &Metrics::full_in_s},
    {"interface_send_bytes", &Metrics::interface_send_bytes},
    {"interface_recv_bytes", &Metrics::interface_recv_bytes},
    {"interface_local_bytes", &Metrics::interface_local_bytes},
    {"interface_messages", &Metrics::interface_messages},
    {"half_s", &Metrics::half_s},
    {"full_s", &Metrics::full_s},
    {"parent_send_bytes", &Metrics::parent_send_bytes},
    {"parent_recv_bytes", &Metrics::parent_recv_bytes},
    {"parent_local_bytes", &Metrics::parent_local_bytes},
    {"parent_messages", &Metrics::parent_messages},
    {"parent_recv_messages", &Metrics::parent_recv_messages},
    {"shell_updates", &Metrics::shell_updates},
    {"odd_link_updates", &Metrics::odd_link_updates},
    {"odd_link_bytes", &Metrics::odd_link_bytes},
    {"odd_save_ms", &Metrics::odd_save_ms},
    {"odd_restore_ms", &Metrics::odd_restore_ms},
    {"odd_restore_wait_s", &Metrics::odd_restore_wait_s},
    {"sample_calls", &Metrics::sample_calls},
    {"sample_send_peers", &Metrics::sample_send_peers},
    {"route_calls", &Metrics::route_calls},
    {"route_send_peers", &Metrics::route_send_peers},
    {"wall_velocity_calls", &Metrics::wall_velocity_calls},
    {"wall_velocity_send_bytes", &Metrics::wall_velocity_send_bytes},
    {"wall_velocity_recv_bytes", &Metrics::wall_velocity_recv_bytes},
    {"wall_velocity_mpi_s", &Metrics::wall_velocity_mpi_s},
    {"wall_pressure_calls", &Metrics::wall_pressure_calls},
    {"wall_pressure_send_bytes", &Metrics::wall_pressure_send_bytes},
    {"wall_pressure_recv_bytes", &Metrics::wall_pressure_recv_bytes},
    {"wall_pressure_mpi_s", &Metrics::wall_pressure_mpi_s},
    {"ibm_sample_storage_bytes", &Metrics::ibm_sample_storage_bytes},
    {"ibm_slot_storage_bytes", &Metrics::ibm_slot_storage_bytes},
    {"ibm_wait_s", &Metrics::ibm_wait_s},
    {"interface_wait_s", &Metrics::interface_wait_s},
    {"parent_wait_s", &Metrics::parent_wait_s},
    {"ibm_source_storage_bytes", &Metrics::ibm_source_storage_bytes},
    {"restrict_s", &Metrics::restrict_s},
    {"snapshot_s", &Metrics::snapshot_s},
    {"interface_recv_messages", &Metrics::interface_recv_messages},
    {"gather_s", &Metrics::gather_s},
    {"reflect_s", &Metrics::reflect_s},
    {"route_s", &Metrics::route_s},
    {"writer_s", &Metrics::writer_s},
    {"apply_s", &Metrics::apply_s},
    {"sample_mpi_s", &Metrics::sample_mpi_s},
    {"route_mpi_s", &Metrics::route_mpi_s},
    {"samples", &Metrics::samples},
    {"sources", &Metrics::sources},
    {"routes", &Metrics::routes},
    {"sample_even_send_bytes", &Metrics::sample_even_send_bytes},
    {"sample_send_bytes", &Metrics::sample_send_bytes},
    {"sample_recv_bytes", &Metrics::sample_recv_bytes},
    {"route_send_bytes", &Metrics::route_send_bytes},
    {"route_recv_bytes", &Metrics::route_recv_bytes},
    {"sample_d2h_bytes", &Metrics::sample_d2h_bytes},
    {"sample_h2d_bytes", &Metrics::sample_h2d_bytes},
    {"route_d2h_bytes", &Metrics::route_d2h_bytes},
    {"route_h2d_bytes", &Metrics::route_h2d_bytes},
};
constexpr Column<Metrics, RouteMetrics> plans[] = {
    {"route_even_", &Metrics::route_even},
    {"route_odd_", &Metrics::route_odd},
    {"return_even_", &Metrics::return_even},
    {"return_odd_", &Metrics::return_odd},
};
constexpr Column<RouteMetrics> plan_columns[] = {
    {"calls", &RouteMetrics::calls},
    {"send_peers", &RouteMetrics::send_peers},
    {"recv_peers", &RouteMetrics::recv_peers},
    {"max_bytes", &RouteMetrics::max_bytes},
    {"send_bytes", &RouteMetrics::send_bytes},
    {"recv_bytes", &RouteMetrics::recv_bytes},
    {"mpi_s", &RouteMetrics::mpi_s},
};
} // namespace

LevelScope::LevelScope(int level) : m_parent(current) {
  if (current)
    current = &rows.at(level);
}

void ReportDevice() {
  char host[MPI_MAX_PROCESSOR_NAME];
  int length = 0;
  BL_MPI_REQUIRE(MPI_Get_processor_name(host, &length));
#ifdef AMREX_USE_CUDA
  auto const* visible = std::getenv("CUDA_VISIBLE_DEVICES");
  using Device = amrex::Gpu::Device;
  amrex::AllPrint() << "LBM_PROFILE_DEVICE rank="
                    << amrex::ParallelDescriptor::MyProc()
                    << " device_id=" << Device::deviceId()
                    << " visible_devices=" << (visible ? visible : "unset")
                    << " hardware=" << std::string(host, length) << '|'
                    << Device::deviceName() << '|' << Device::devicePropMajor()
                    << '.' << Device::devicePropMinor() << '|'
                    << Device::totalGlobalMem()
                    << " uuid=" << input::DeviceUUID() << '\n';
#else
  amrex::AllPrint() << "LBM_PROFILE_DEVICE rank="
                    << amrex::ParallelDescriptor::MyProc()
                    << " backend=cpu hardware=" << std::string(host, length)
                    << '\n';
#endif
}

void Begin(int levels) {
  rows.assign(levels, {});
  current = &rows.front();
#ifdef AMREX_USE_CUDA
  // Events never span a completed Halo. No allocation inside timed steps.
  intervals.resize(amrex::Gpu::numGpuStreams() + 8);
  for (auto& interval : intervals) {
    AMREX_GPU_SAFE_CALL(cudaEventCreate(&interval.start));
    AMREX_GPU_SAFE_CALL(cudaEventCreate(&interval.stop));
  }
#endif
}

#ifdef AMREX_USE_CUDA
StreamTimer::StreamTimer(double Metrics::* field, bool active) {
  if (!current || !active)
    return;
  auto& interval = intervals.at(used++);
  interval.total = &(current->*field);
  interval.stream = amrex::Gpu::gpuStream();
  AMREX_GPU_SAFE_CALL(cudaEventRecord(interval.start, interval.stream));
  m_slot = used;
}

StreamTimer::~StreamTimer() {
  if (m_slot) {
    auto const& interval = intervals[m_slot - 1];
    AMREX_GPU_SAFE_CALL(cudaEventRecord(interval.stop, interval.stream));
  }
}

void CollectStreamTimers() {
  // Consume events only after an existing fence on all recorded streams.
  for (std::size_t index = 0; index < used; ++index) {
    auto const& interval = intervals[index];
    float ms = 0;
    AMREX_GPU_SAFE_CALL(
        cudaEventElapsedTime(&ms, interval.start, interval.stop));
    *interval.total += ms;
  }
  used = 0;
}
#else
void CollectStreamTimers() {}
#endif

void Finish(double elapsed) {
  if (!current)
    return;
  current = nullptr;
#ifdef AMREX_USE_CUDA
  AMREX_ALWAYS_ASSERT(used == 0);
  for (auto& interval : intervals) {
    AMREX_GPU_SAFE_CALL(cudaEventDestroy(interval.start));
    AMREX_GPU_SAFE_CALL(cudaEventDestroy(interval.stop));
  }
  intervals.clear();
  auto const device_used = input::DeviceUsedBytes();
#else
  constexpr std::size_t device_used = 0;
#endif
  namespace pd = amrex::ParallelDescriptor;
  rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
  // One compact row per rank at a time on the I/O rank, outside timing.
  constexpr int width =
      4 + std::size(columns) + std::size(plans) * std::size(plan_columns);
  std::vector<double> received(
      pd::IOProcessor() ? std::size_t(width) * pd::NProcs() : 0);
  for (std::size_t level = 0; level < rows.size(); ++level) {
    double local[width]{elapsed, double(usage.ru_maxrss), double(device_used),
                        double(amrex::TotalBytesAllocatedInFabsHWM())};
    int next = 4;
    for (auto const& column : columns)
      local[next++] = rows[level].*column.field;
    for (auto const& plan : plans)
      for (auto const& column : plan_columns)
        local[next++] = (rows[level].*plan.field).*column.field;
    BL_MPI_REQUIRE(MPI_Gather(local, width, MPI_DOUBLE, received.data(), width,
                              MPI_DOUBLE, pd::IOProcessorNumber(),
                              pd::Communicator()));
    if (!pd::IOProcessor())
      continue;
    for (int rank = 0; rank < pd::NProcs(); ++rank) {
      auto const* row = received.data() + std::size_t(rank) * width;
      amrex::Print output;
      output << std::setprecision(16) << "LBM_MPI_PROFILE level=" << level
             << " rank=" << rank << " window_s=" << row[0]
             << " peak_rss_kib=" << row[1]
             << " device_used_end_bytes=" << row[2]
             << " peak_fab_bytes=" << row[3];
      next = 4;
      for (auto const& column : columns)
        output << " " << column.name << "=" << row[next++];
      for (auto const& plan : plans)
        for (auto const& column : plan_columns)
          output << " " << plan.name << column.name << "=" << row[next++];
      output << '\n';
    }
  }
  rows.clear();
}
} // namespace lbm3d::profile
