#ifndef LBM3D_RUN_DIAGNOSTICS_H_
#define LBM3D_RUN_DIAGNOSTICS_H_

#include <string>

namespace lbm3d {

class LBM3D;

// Application diagnostics; numerical stepping and stop rules stay in Driver.
class RunDiagnostics {
public:
  RunDiagnostics();

  bool ObservesSteps() const { return m_metrics_interval > 0 || m_timing; }
  int MetricsInterval() const { return m_metrics_interval; }
  bool FieldSummary() const { return m_field_summary; }
  bool Timing() const { return m_timing; }

  void AfterStep(LBM3D const& solver);
  void Finish(LBM3D const& solver);

private:
  int m_metrics_interval = 0;
  bool m_field_summary = false;
  bool m_timing = false;
  std::string m_sample_plane_path;
  int m_sample_plane_axis = 1;
  int m_sample_plane_index = 0;
  int m_last_metrics_step = -1;
  double m_measured_start = 0.0;
};

} // namespace lbm3d

#endif
