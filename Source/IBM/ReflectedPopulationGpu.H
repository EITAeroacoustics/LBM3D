#ifndef LBM3D_IBM_REFLECTED_POPULATION_GPU_H_
#define LBM3D_IBM_REFLECTED_POPULATION_GPU_H_

#include "ReflectedStorage.H"
#include "PostCollisionCellSampler.H"

#include <BoundaryPlan.H>
#include <ReflectedTransportData.H>

#include <AMReX_Geometry.H>
#include <AMReX_GpuContainers.H>

#include <array>
#include <optional>
#include <span>
#include <vector>
#include <BodyRegion.H>

namespace lbm3d::ibm {

namespace detail {
class ReflectedSampleIndex;
}

struct ReflectedTargetRoute;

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
  ReflectedPopulationGpu(std::vector<case_io::TransportSourceData> sources,
                         std::vector<case_io::GradientStencilData> gradients,
                         std::vector<case_io::CellIndex> const& cells);
  // Only the correction passes the same records it already canonicalized
  // before constructing both AA plans. Directions of the same EB cell share
  // one fluid moment record. Direct callers may provide any order.
  struct CanonicalSources {
    std::size_t path_count; // Before equal target keys are combined.
  };
  // Borrow the AA plan only during construction. Even an empty plan must
  // match exactly. Standalone callers omit it to retain keys and offsets.
  ReflectedPopulationGpu(
      std::vector<case_io::TransportSourceData> sources,
      std::vector<case_io::GradientStencilData> gradients,
      detail::ReflectedSampleIndex const& cells,
      std::optional<std::span<ReflectedTargetRoute const>> expected_routes =
          std::nullopt,
      std::optional<CanonicalSources> canonical = std::nullopt);

  std::size_t SourceCount() const noexcept { return m_jobs.size(); }
  // Materialize the canonical keys only for a host reference comparison.
  std::vector<ReflectedSourceKey> Sources() const;
  std::vector<ReflectedRouteKey> const& Routes() const noexcept {
    return m_route_keys;
  }
  std::vector<int> const& RouteOffsets() const noexcept {
    return m_route_offsets;
  }

  std::size_t SourceStorageBytes() const noexcept {
    return detail::PayloadBytes(m_load_cells, m_load_moments, m_source_masses);
  }

  // Reserve once during setup if any step can consume loads. RoutesOnly
  // still evaluates and validates all moments, but persists no source rows.
  enum class SourceOutput { RoutesOnly, Loads, HostReference };
  void ReserveLoads(std::size_t body_chunks = 0);
  std::size_t UploadHostBytes() const { return m_upload_host_bytes; }
  amrex::Gpu::DeviceVector<double> const&
  ComputeDevice(amrex::Gpu::DeviceVector<PostCollisionCellValues> const& values,
                SourceOutput output = SourceOutput::Loads);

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
  struct LoadRange {
    int first, end;
  };
  // Reduce this step's reflected mass and hit first moment on GPU. The
  // returned six FP64 values are local to this MPI rank and are impulses,
  // before division by the time step. Optional caller-owned storage accumulates
  // six values per planned body in plan order. Both downloads finish on return.
  ReflectedBodyLoad ReduceBodyLoad(amrex::Geometry const& geometry,
                                   std::array<double, 3> const& moment_center,
                                   std::span<double> loads = {});

  // CUDA extended lambdas require their device record types to be accessible.
  struct alignas(16) LoadMoments {
    double reflected_mass;
    std::array<double, 3> reflected_first_mass_moment;
  };

  struct SourceJob {
    // A direction and a warp-local stride share one word. This leaves
    // room for the full-width index of the cell shared by all its jobs.
    unsigned short incoming_direction;
    unsigned short route_stride;
    int source_cell_index;
    unsigned int first_term;
    int first_route;
    int route_count;
    int first_output;
    double fluid_volume;
  };

  // One row per source cell. Only its leading term has a neighbor count.
  struct GradientTerm {
    int cell_index;
    int neighbor_count;
    std::array<double, 3> coefficient;
  };

  struct RouteFlags {
    static constexpr unsigned char reflected = 1, last_for_target = 2;
    unsigned char bits;

    AMREX_GPU_HOST_DEVICE bool Reflected() const noexcept {
      return bits & reflected;
    }
    AMREX_GPU_HOST_DEVICE bool LastForTarget() const noexcept {
      return bits & last_for_target;
    }
  };

  struct BodyLoadPartial {
    double impulse[3];
    double torque_impulse[3];
  };

  // CUDA requires the enclosing function of the device lambda to be public.
  void Evaluate(amrex::Gpu::DeviceVector<PostCollisionCellValues> const& values,
                SourceOutput output);

  void AddStorage(detail::ReflectedStorage& bytes) const {
    bytes.Count(bytes.host, m_source_cells, m_route_keys, m_route_offsets,
                m_result.source_masses);
    m_first_failure.AddStorage(bytes);
    bytes.Count(bytes.device, m_load_cells, m_load_moments, m_source_masses);
    bytes.Count(bytes.device, m_jobs, m_hit, m_terms, m_route_volumes,
                m_route_flags, m_route_masses, m_body_indices, m_body_chunks,
                m_body_ranges, m_body_totals, m_load_partials, m_load_total);
    for (auto const& axis : m_route_moments)
      bytes.Count(bytes.device, axis);
    bytes.Count(bytes.pinned, m_host_bodies, m_host_source_masses, m_host_load,
                m_result.route_masses);
  }

private:
  // Source jobs are contiguous by cell, then ascending incoming direction.
  struct SourceCell {
    case_io::CellIndex cell;
    unsigned directions;
  };
  std::vector<SourceCell> m_source_cells;
  ReflectedSourceKey FailedSource(int index) const;
  std::vector<ReflectedRouteKey> m_route_keys;
  std::vector<int> m_route_offsets;
  std::size_t m_upload_host_bytes = 0;
  std::size_t m_cell_count = 0;
  std::size_t m_planned_bodies = 0;
  bool m_same_load_chunks = false;
  bool m_loads_valid = false;
  lbm3d::detail::BoundaryPlan<SourceJob> m_jobs;
  // Twelve columns in source order. Each axis has one first moment
  // followed by the three coefficients of the translated second moment.
  amrex::Gpu::DeviceVector<double> m_hit;
  amrex::Gpu::DeviceVector<GradientTerm> m_terms;
  amrex::Gpu::DeviceVector<double> m_route_volumes;
  std::array<amrex::Gpu::DeviceVector<double>, 3> m_route_moments;
  amrex::Gpu::DeviceVector<RouteFlags> m_route_flags;
  amrex::Gpu::DeviceVector<double> m_route_masses;
  amrex::Gpu::DeviceVector<case_io::CellIndex> m_load_cells;
  amrex::Gpu::DeviceVector<LoadMoments> m_load_moments;
  // Full per-source records are requested only by the host reference.
  amrex::Gpu::DeviceVector<ReflectedSourceMass> m_source_masses;
  // Lowest source index first, then its diagnostic code in the low byte.
  using Failure = unsigned long long;
  detail::FirstFailure<Failure> m_first_failure;
  amrex::Gpu::DeviceVector<int> m_body_indices;
  lbm3d::detail::BoundaryPlan<LoadRange> m_body_chunks;
  amrex::Gpu::DeviceVector<LoadRange> m_body_ranges;
  amrex::Gpu::DeviceVector<BodyLoadPartial> m_body_totals;
  amrex::Gpu::PinnedVector<BodyLoadPartial> m_host_bodies;
  amrex::Gpu::DeviceVector<BodyLoadPartial> m_load_partials;
  amrex::Gpu::DeviceVector<BodyLoadPartial> m_load_total;
  amrex::Gpu::PinnedVector<ReflectedSourceMass> m_host_source_masses;
  amrex::Gpu::PinnedVector<BodyLoadPartial> m_host_load;
  ReflectedPopulationGpuResult m_result;
};

} // namespace lbm3d::ibm

#endif
