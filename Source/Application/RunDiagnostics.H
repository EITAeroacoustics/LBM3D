#ifndef LBM3D_RUN_DIAGNOSTICS_H_
#define LBM3D_RUN_DIAGNOSTICS_H_

#include "OutputMask.H"
#include "SamplePointPlan.H"
#include <array>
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
struct VolumeRegion;
class CompositeStateSampler;
class FixedHierarchyDriver;
class ProbeSeries;
struct SolverParameters;

struct DiagnosticsConfig {
  explicit DiagnosticsConfig(amrex::Geometry const& output_geometry);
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
    bool legacy_output = false;
    std::string name;
  };

  bool needs_mask = false;
  int series_interval = 0;
  int metrics_interval = 0;
  bool field_summary = false;
  bool timing = false;
  bool mpi_profile = false;
  std::array<SamplePlaneRequest, 2> sample_planes;
  std::string volume_path, surface_path;
  std::vector<std::string> output_paths;
  std::string sample_points_input;
  std::string sample_points_output;
  std::vector<ProbeGroupRequest> probe_groups;
};

// Application diagnostics; numerical stepping and stop rules stay in Driver.
class RunDiagnostics {
public:
  static constexpr int timing_warmup_steps = 10;
  static constexpr int timing_measured_steps = 50;
  static constexpr int timing_end_step =
      timing_warmup_steps + timing_measured_steps;

  explicit RunDiagnostics(DiagnosticsConfig config);
  ~RunDiagnostics();

  std::string const& SurfacePath() const { return m_config.surface_path; }
  // I/O rank only. Includes temporary names used for atomic publication.
  std::vector<std::string> const& OutputPaths() const {
    return m_config.output_paths;
  }
  std::string OutputKey(std::string const& path) const;
  void
  PlanProbeInputs(std::vector<sample_point_detail::PointLevel> const& levels);
  void ValidateTimingRun(SolverParameters const& parameters) const;
  void ConfigureProbeSeries(std::vector<LBM3D const*> levels,
                            bool protect_probe_files);

  // Called once per level with the rank-local records already read for IBM.
  OutputMask* RequestedMask() {
    return m_config.needs_mask ? &m_mask : nullptr;
  }
  bool HasProbes() const { return !m_config.probe_groups.empty(); }
  bool SeriesEnabled() const { return m_config.series_interval > 0; }
  bool FrameDue(int step, bool final = false) const {
    return SeriesEnabled() && step != m_last_frame &&
           (m_last_frame < 0 || final || step % m_config.series_interval == 0);
  }
  int WriteFrame(std::vector<LBM3D const*> const& levels,
                 std::vector<amrex::BoxArray> const& covered);
  void PublishFrames() const;
  std::string FlushProbesForCheckpoint();
  bool ObservesSteps() const {
    return m_config.metrics_interval > 0 || m_config.timing || HasProbes();
  }
  int MetricsInterval() const { return m_config.metrics_interval; }
  bool FieldSummary() const { return m_config.field_summary; }
  bool Timing() const { return m_config.timing; }

  void AfterStep(LBM3D const& solver);
  void Finish(LBM3D const& solver);
  void ValidateRefinedOptions() const;
  // Return the composite mass only when this step emits metrics.
  std::optional<double> AfterStep(FixedHierarchyDriver const& hierarchy);
  // Return the final composite mass, reusing this step's metrics if available.
  double Finish(FixedHierarchyDriver const& hierarchy);

private:
  DiagnosticsConfig const m_config;
  void EnsureCompositeSampler(FixedHierarchyDriver const& hierarchy);
  void RecordTiming(int step, int levels);
  void RequireCompletedTiming(int step) const;
  double PrintCompositeMetrics(FixedHierarchyDriver const& hierarchy);
  OutputMask m_mask;
  std::vector<VolumeRegion> m_volume_plan;
  int m_first_frame = -1, m_last_frame = -1;
  std::vector<sample_point_detail::DistributedPoints> m_probe_plans;
  std::vector<std::unique_ptr<ProbeSeries>> m_probe_series;
  int m_last_metrics_step = -1;
  double m_last_composite_mass = 0.0;
  std::unique_ptr<CompositeStateSampler> m_composite_sampler;
  double m_measured_start = 0.0;
  bool m_timing_completed = false;
};

} // namespace lbm3d

#endif
