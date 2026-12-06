#ifndef LBM3D_RUN_DIAGNOSTICS_H_
#define LBM3D_RUN_DIAGNOSTICS_H_

#include <AMReX_BoxArray.H>
#include <AMReX_Geometry.H>

#include <array>
#include <optional>
#include <string>
#include <vector>

namespace lbm3d {

class LBM3D;
struct SolverParameters;

// Collective across ranks; reduce body impulses and report force per unit time.
void ReduceAndPrintIbmLoad(int step, double time_step,
                           std::array<double, 3> const& local_force,
                           std::array<double, 3> const& local_torque);

// Application diagnostics; numerical stepping and stop rules stay in Driver.
class RunDiagnostics {
public:
  static constexpr int timing_warmup_steps = 10;
  static constexpr int timing_measured_steps = 50;
  static constexpr int timing_end_step =
      timing_warmup_steps + timing_measured_steps;

  explicit RunDiagnostics(amrex::Geometry const& output_geometry);

  void ValidateTimingRun(SolverParameters const& parameters,
                         int ibm_load_interval) const;

  bool ObservesSteps() const { return m_metrics_interval > 0 || m_timing; }
  int MetricsInterval() const { return m_metrics_interval; }
  bool FieldSummary() const { return m_field_summary; }
  bool Timing() const { return m_timing; }

  void AfterStep(LBM3D const& solver);
  void Finish(LBM3D const& solver);
  void ValidateRefinedOptions() const;
  void AfterStep(std::vector<LBM3D const*> const& levels,
                 std::vector<amrex::BoxArray> const& covered_regions);
  void Finish(std::vector<LBM3D const*> const& levels,
              std::vector<amrex::BoxArray> const& covered_regions);
  // Available after the composite metrics for this step have been printed.
  double CompositeMassAtStep(int step) const;

private:
  void RecordTiming(int step, bool refined);
  void RequireCompletedTiming(int step) const;
  void
  PrintCompositeMetrics(std::vector<LBM3D const*> const& levels,
                        std::vector<amrex::BoxArray> const& covered_regions);
  int m_metrics_interval = 0;
  bool m_field_summary = false;
  bool m_timing = false;
  std::string m_sample_plane_path;
  int m_sample_plane_axis = 1;
  int m_sample_plane_index = 0;
  bool m_has_sample_plane_position = false;
  std::string m_sample_points_input;
  std::string m_sample_points_output;
  int m_last_metrics_step = -1;
  std::optional<double> m_last_composite_mass;
  double m_measured_start = 0.0;
  bool m_timing_completed = false;
};

} // namespace lbm3d

#endif
