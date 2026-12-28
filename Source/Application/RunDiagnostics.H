#ifndef LBM3D_RUN_DIAGNOSTICS_H_
#define LBM3D_RUN_DIAGNOSTICS_H_

#include "OutputMask.H"
#include "VolumeFormat.H"
#include <CentroidBudget.H>
#include "PointLayout.H"
#include "StepObserver.H"
#include <SampleStorage.H>
#include <FilePlan.H>
#include <CompositeMetrics.H>
#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace amrex {
class Geometry;
class BoxArray;
} // namespace amrex

namespace lbm3d {

class LBM3D;
class CompositeStateSampler;
class FixedHierarchyDriver;
struct SolverParameters;
namespace detail {
struct RunWindow;
}

struct DiagnosticsConfig {
  static constexpr int timing_warmup_steps = 10;
  static constexpr int timing_measured_steps = 20;
  static constexpr int timing_end_step =
      timing_warmup_steps + timing_measured_steps;

  void ValidateTimingRun(SolverParameters const& parameters) const;
  void ValidateRefinedOptions() const;
  bool HasGridFields() const;
  bool HasScientificFields() const {
    return !surface_path.empty() || HasGridFields();
  }
  bool HasProbes() const { return !probe_groups.empty(); }
  bool NeedsPointPlan() const { return HasProbes() || sample_points_linear; }
  explicit DiagnosticsConfig(
      amrex::Geometry const& output_geometry,
      std::vector<input::OutputFile> const* user_outputs = nullptr);
  struct SamplePlaneRequest {
    std::string path;
    int axis = 1;
    int index = 0;
    bool has_position = false;
  };
  struct ProbeGroupRequest {
    std::string input;
    std::string output;
    std::vector<std::string> fields;
    int interval_steps = 1;
    std::string name;
    bool linear = true;
  };

  bool needs_mask = false;
  bool report_storage = false;
  int series_interval = 0;
  int metrics_interval = 0;
  bool open_mass_balance = false;
  int wall_interval = 0;
  int planar_profile_interval = 0;
  bool field_summary = false;
  bool timing = false;
  bool mpi_profile = false;
  std::array<SamplePlaneRequest, 2> sample_planes;
  VolumeRequest volume;
  std::string surface_path, wall_path;
  std::vector<input::OutputFile> outputs;
  std::string sample_points_input;
  std::string sample_points_output;
  bool sample_points_linear = false;
  std::vector<ProbeGroupRequest> probe_groups;
};

std::unique_ptr<StepObserver> MakePlanarWallObserver(int interval, int layer,
                                                     double nu);
std::unique_ptr<StepObserver> MakePlanarProfile(int interval,
                                                std::array<double, 3> force);

// Prepared once with the same rank-local mask for preflight and execution.
// Surface sampling borrows the mask. Keep this object at a stable address.
struct PreparedDiagnostics {
  SampleStorage sampling_capacity;
  CentroidBudget centroid_budget;
  OutputMask mask;
  struct ProbePlans {
    std::size_t location_bytes = 0;
    bool report_storage = false;
    std::vector<DistributedPoints> inputs;
    std::vector<ProbeBatch> groups;
    SampleStorage PlannedStorage() const;
  } probes;
  std::vector<std::unique_ptr<StepObserver>> observers;
  void Prepare(DiagnosticsConfig const& config,
               std::vector<PointLevel> const& levels,
               detail::RunWindow const* window = nullptr,
               int checkpoint_interval = 0);
};

// Application diagnostics; numerical stepping and stop rules stay in the solver
// drivers.
class RunDiagnostics {
public:
  // Session owns the level list and drivers. Populate before
  // InitializeObservers, then keep the list stable until all observers are
  // destroyed.
  RunDiagnostics(DiagnosticsConfig const& config, PreparedDiagnostics& prepared,
                 StepObserver::Levels& levels, bool protect_files = false);
  ~RunDiagnostics();

  void InitializeObservers();

  bool SeriesEnabled() const { return m_config.series_interval > 0; }
  int SeriesInterval() const { return m_config.series_interval; }
  bool FrameDue(int step, bool final = false) const {
    return SeriesEnabled() && step != m_last_frame &&
           (m_last_frame < 0 || final || step % m_config.series_interval == 0);
  }
  int WriteFrame(std::vector<amrex::BoxArray> const& covered);
  bool HasGridFields() const { return m_config.HasGridFields(); }
  // A snapshot is released inside Finish. Preserve only its measured bytes.
  SampleStorage GridStorage() const { return m_grid_storage; }
  void PublishFrames();
  void ValidateCheckpoint(std::vector<LBM3D const*> const& levels);
  std::string PrepareCheckpoint();
  int StepInterval() const {
    return m_config.timing || !m_observers.empty() ? 1
                                                   : m_config.metrics_interval;
  }
  bool Sampled(int step) const { return step == m_last_metrics_step; }
  double LatticeMass(LBM3D const& base, FixedHierarchyDriver const* hierarchy);
  int MetricsInterval() const { return m_config.metrics_interval; }
  bool FieldSummary() const { return m_config.field_summary; }
  bool Timing() const { return m_config.timing; }

  void AfterStep(LBM3D const& solver);
  void Finish(LBM3D const& solver);
  // Return the composite mass only when this step emits metrics.
  std::optional<double> AfterStep(FixedHierarchyDriver const& hierarchy);
  // Return the final composite mass, reusing this step's metrics if available.
  double Finish(FixedHierarchyDriver const& hierarchy);

private:
  DiagnosticsConfig const& m_config;
  void EnsureCompositeSampler(FixedHierarchyDriver const& hierarchy);
  void RecordTiming(int step, int levels);
  void RequireCompletedTiming(int step) const;
  void PrintSingleMetrics(LBM3D const& solver);
  double PrintCompositeMetrics(FixedHierarchyDriver const& hierarchy);
  OutputMask& m_mask;
  struct FieldPlan;
  std::unique_ptr<FieldPlan> m_fields;
  SampleStorage m_grid_storage;
  void FinishFields(std::vector<amrex::BoxArray> const& covered);
  int m_first_frame = -1, m_last_frame = -1;
  // Run all registered observers before deciding whether to publish metrics.
  bool ObserveStep(int step, int levels);
  void FinishObservers();
  StepObserver::Levels const& m_levels;
  std::string m_probe_segments;
  std::weak_ptr<sample_point_detail::PointPlan const> m_final_points;
  std::vector<std::unique_ptr<StepObserver>> m_observers;
  CompositeMoments const& CurrentMoments(FixedHierarchyDriver const& hierarchy);
  CompositeMoments m_moments{};
  int m_moments_step = -1;
  int m_validated_step = -1;
  int m_last_metrics_step = -1;
  double m_single_mass = 0.0;
  std::unique_ptr<CompositeStateSampler> m_composite_sampler;
  double m_measured_start = 0.0;
  bool m_timing_completed = false;
};

} // namespace lbm3d

#endif
