#ifndef LBM3D_RUN_DIAGNOSTICS_H_
#define LBM3D_RUN_DIAGNOSTICS_H_

#include "OutputMask.H"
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
namespace sample_point_detail {
struct PointLevel;
}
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

  void ValidateProbeInputs(
      std::vector<sample_point_detail::PointLevel> const& levels);
  void ValidateTimingRun(SolverParameters const& parameters) const;
  void ConfigureProbeSeries(std::vector<LBM3D const*> levels,
                            bool protect_probe_files);

  // Called once per level with the rank-local records already read for IBM.
  OutputMask* RequestedMask() { return m_needs_mask ? &m_mask : nullptr; }
  bool HasProbes() const { return !m_probe_groups.empty(); }
  bool SeriesEnabled() const { return m_series_interval > 0; }
  bool FrameDue(int step, bool final = false) const {
    return SeriesEnabled() && step != m_last_frame &&
           (m_last_frame < 0 || final || step % m_series_interval == 0);
  }
  int WriteFrame(std::vector<LBM3D const*> const& levels,
                 std::vector<amrex::BoxArray> const& covered);
  void PublishFrames() const;
  std::string FlushProbesForCheckpoint();
  bool ObservesSteps() const {
    return m_metrics_interval > 0 || m_timing || HasProbes();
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

  void EnsureCompositeSampler(FixedHierarchyDriver const& hierarchy);
  void RecordTiming(int step, int levels);
  void RequireCompletedTiming(int step) const;
  double PrintCompositeMetrics(FixedHierarchyDriver const& hierarchy);
  bool m_needs_mask = false;
  OutputMask m_mask;
  std::vector<VolumeRegion> m_volume_plan;
  int m_series_interval = 0, m_first_frame = -1, m_last_frame = -1;
  int m_metrics_interval = 0;
  bool m_field_summary = false;
  bool m_timing = false;
  bool m_mpi_profile = false;
  std::array<SamplePlaneRequest, 2> m_sample_planes;
  std::string m_volume_path;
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
