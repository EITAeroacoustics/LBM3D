#ifndef LBM3D_IBM_REFLECTED_POPULATION_GPU_H_
#define LBM3D_IBM_REFLECTED_POPULATION_GPU_H_

#include "PostCollisionCellSampler.H"

#include <ReflectedTransportData.H>

#include <AMReX_Geometry.H>
#include <AMReX_GpuContainers.H>

#include <array>
#include <vector>
#include <map>
#include <BodyRegion.H>

namespace lbm3d::ibm {

struct ReflectedSourceKey {
  case_io::CellIndex cell;
  int incoming_direction;
};

struct ReflectedRouteKey {
  case_io::CellIndex source_cell;
  int incoming_direction;
  case_io::CellIndex target_cell;
  int outgoing_direction;
};

struct ReflectedSourceMass {
  double limiter = 1.0;
  double source_mass = 0.0;
  double reflected_mass = 0.0;
  // Integral of position times reflected population mass, measured from the
  // source cell's lower corner. The caller supplies the physical origin when
  // forming body torque.
  std::array<double, 3> reflected_first_mass_moment{};
};

struct ReflectedPopulationGpuResult {
  amrex::Gpu::PinnedVector<double> route_masses;
  std::vector<ReflectedSourceMass> source_masses;
};

struct ReflectedBodyLoad {
  std::array<double, 3> impulse{};
  std::array<double, 3> torque_impulse{};
};

// Source and route metadata are canonicalized once. Each call evaluates all
// source/q gradients and route integrals on GPU from the current postcollision
// populations. Cell values must use exactly the order of the supplied Cells().
class ReflectedPopulationGpu {
public:
  struct DepartureBounds {
    double low[3], high[3];
    double floor;
  };
  using BoundsMap =
      std::map<std::pair<case_io::CellIndex, int>, DepartureBounds>;
  ReflectedPopulationGpu(std::vector<case_io::TransportSourceData> sources,
                         std::vector<case_io::GradientStencilData> gradients,
                         std::vector<case_io::CellIndex> const& cells,
                         BoundsMap const& bounds = {});

  std::vector<ReflectedSourceKey> const& Sources() const noexcept {
    return m_source_keys;
  }
  std::vector<ReflectedRouteKey> const& Routes() const noexcept {
    return m_route_keys;
  }
  std::vector<int> const& RouteOffsets() const noexcept {
    return m_route_offsets;
  }

  // The correction checks route order once during initialization. Neither
  // route keys nor offsets are needed by the per-step GPU calculation.
  void ReleaseRouteMetadata();

  // Production consumes these device values before the next calculation.
  amrex::Gpu::DeviceVector<double> const& ComputeDevice(
      amrex::Gpu::DeviceVector<PostCollisionCellValues> const& values);

  // Host reference checks only. Source masses stay on GPU for load reduction
  // and validity checks. Request their host copy only for a diagnostic or
  // reference comparison. The result is owned by this sampler and remains valid
  // until Compute is called again. Reusing it avoids allocating route output on
  // every step.
  ReflectedPopulationGpuResult const&
  Compute(std::vector<PostCollisionCellValues> const& values,
          bool include_source_masses = true);

  // For named assemblies only, group references to the original source jobs.
  // Neither the source order nor the unique AA target writer changes.
  void PlanBodyLoads(std::vector<BodyRegion> const& bodies);
  void AccumulateBodyLoads(amrex::Geometry const& geometry,
                           std::array<double, 3> const& center,
                           std::vector<double>& loads);
  struct LoadRange {
    int first, end;
  };
  // Reduce this step's reflected mass and hit first moment on GPU. The
  // returned six FP64 values are local to this MPI rank and are impulses,
  // before division by the time step.
  ReflectedBodyLoad ReduceBodyLoad(amrex::Geometry const& geometry,
                                   std::array<double, 3> const& moment_center);

  // CUDA extended lambdas require their device record types to be accessible.
  void EnableWallTrace() { m_wall_trace.resize(4 * m_source_keys.size()); }
  auto const& WallBounds() const { return m_bounds; }
  auto const& WallTrace() const { return m_wall_trace; }
  struct SourceJob {
    int cell_index;
    int source_cell[3];
    int incoming_direction;
    int velocity[3];
    int first_neighbor;
    int neighbor_count;
    int first_route;
    int route_count;
    double fluid_volume;
    double fluid_first_moment[3];
    double hit_first_moment[3];
    double hit_second_moment[6];
    double source_coefficient[3];
  };

  struct NeighborJob {
    int cell_index;
    double coefficient[3];
  };

  struct RouteJob {
    double volume;
    double first_moment[3];
    int reflected;
    int output_index;
  };

  struct BodyLoadPartial {
    double impulse[3];
    double torque_impulse[3];
  };

  // CUDA requires the enclosing function of the device lambda to be public.
  void Evaluate(amrex::Gpu::DeviceVector<PostCollisionCellValues> const& values,
                bool include_source_masses);

  template <bool guarded, bool capture = false>
  void EvaluateSources(
      amrex::Gpu::DeviceVector<PostCollisionCellValues> const& values,
      bool include_source_masses);

private:
  amrex::Gpu::DeviceVector<double> m_wall_trace;
  amrex::Gpu::DeviceVector<DepartureBounds> m_bounds;
  std::vector<ReflectedSourceKey> m_source_keys;
  std::vector<ReflectedRouteKey> m_route_keys;
  std::vector<int> m_route_offsets;
  std::size_t m_cell_count = 0;
  bool m_has_computed = false;
  amrex::Gpu::DeviceVector<SourceJob> m_jobs;
  amrex::Gpu::DeviceVector<NeighborJob> m_neighbors;
  amrex::Gpu::DeviceVector<RouteJob> m_routes;
  amrex::Gpu::DeviceVector<double> m_route_masses;
  amrex::Gpu::DeviceVector<ReflectedSourceMass> m_source_masses;
  amrex::Gpu::DeviceVector<int> m_status;
  amrex::Gpu::DeviceVector<int> m_first_failure;
  amrex::Gpu::DeviceVector<int> m_body_indices;
  amrex::Gpu::DeviceVector<LoadRange> m_body_chunks, m_body_ranges;
  amrex::Gpu::DeviceVector<BodyLoadPartial> m_body_totals;
  amrex::Gpu::PinnedVector<BodyLoadPartial> m_host_bodies;
  amrex::Gpu::DeviceVector<BodyLoadPartial> m_load_partials;
  amrex::Gpu::DeviceVector<BodyLoadPartial> m_load_total;
  amrex::Gpu::PinnedVector<ReflectedSourceMass> m_host_source_masses;
  amrex::Gpu::PinnedVector<int> m_host_first_failure;
  amrex::Gpu::PinnedVector<int> m_host_failure_reason;
  amrex::Gpu::PinnedVector<BodyLoadPartial> m_host_load;
  ReflectedPopulationGpuResult m_result;
};

} // namespace lbm3d::ibm

#endif
