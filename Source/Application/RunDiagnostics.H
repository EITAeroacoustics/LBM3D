#ifndef LBM3D_RUN_DIAGNOSTICS_H_
#define LBM3D_RUN_DIAGNOSTICS_H_

#include <array>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace amrex {
class Geometry;
} // namespace amrex

namespace lbm3d {

class LBM3D;
class CompositeStateSampler;
class FixedHierarchyDriver;
class ProbeSeries;
struct SolverParameters;

// Application diagnostics; numerical stepping and stop rules stay in Driver.
class RunDiagnostics {
public:
  static constexpr int timing_warmup_steps = 10;
  static constexpr int timing_measured_steps = 50;
  static constexpr int timing_end_step =
      timing_warmup_steps + timing_measured_steps;

  explicit RunDiagnostics(amrex::Geometry const& output_geometry);
  ~RunDiagnostics();

  void ValidateProbeInputs(amrex::Geometry const& geometry) const;
  void ValidateTimingRun(SolverParameters const& parameters) const;
  void ConfigureProbeSeries(std::vector<LBM3D const*> levels,
                            bool protect_probe_files);

  bool ObservesSteps() const {
    return m_metrics_interval > 0 || m_timing || ProbeSeriesRequested();
  }
  int MetricsInterval() const { return m_metrics_interval; }
  bool FieldSummary() const { return m_field_summary; }
  bool Timing() const { return m_timing; }

  void AfterStep(LBM3D const& solver);
  void Finish(LBM3D const& solver);
  void ValidateRefinedOptions() const;
  // Return the composite mass only when this step emits metrics.
  std::optional<double> AfterStep(FixedHierarchyDriver const& hierarchy);
  // Return the final composite mass, reusing this step's metrics if available.
  double Finish(FixedHierarchyDriver const& hierarchy);

private:
  void LoadInput(amrex::Geometry const& output_geometry);
  bool ProbeSeriesRequested() const { return !m_probe_groups.empty(); }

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
  };

  void EnsureCompositeSampler(FixedHierarchyDriver const& hierarchy);
  void RecordTiming(int step, bool refined);
  void RequireCompletedTiming(int step) const;
  double PrintCompositeMetrics(FixedHierarchyDriver const& hierarchy);
  int m_metrics_interval = 0;
  bool m_field_summary = false;
  bool m_timing = false;
  std::array<SamplePlaneRequest, 2> m_sample_planes;
  std::string m_sample_points_input;
  std::string m_sample_points_output;
  std::vector<ProbeGroupRequest> m_probe_groups;
  std::vector<std::unique_ptr<ProbeSeries>> m_probe_series;
  int m_last_metrics_step = -1;
  double m_last_composite_mass = 0.0;
  std::unique_ptr<CompositeStateSampler> m_composite_sampler;
  double m_measured_start = 0.0;
  bool m_timing_completed = false;
};

} // namespace lbm3d

#endif
