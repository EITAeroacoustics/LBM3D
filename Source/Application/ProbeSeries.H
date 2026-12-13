#ifndef LBM3D_PROBE_SERIES_H_
#define LBM3D_PROBE_SERIES_H_

#include <memory>
#include <string>
#include <vector>

namespace lbm3d {

class LBM3D;

// Fixed-cell samples at completed coarse steps. The grid/rank plan is built
// once; only selected fields in bounded batches are gathered and written.
class ProbeSeries {
public:
  static std::string PartialOutputPath(std::string const& output_path);

  ProbeSeries(std::vector<LBM3D const*> levels, std::string const& input_path,
              std::string const& output_path, int interval_steps,
              std::vector<std::string> fields, bool legacy_output,
              bool protect_files);
  ~ProbeSeries();
  void RecordCoarseStep(int coarse_step);
  void Finish();

private:
  struct Impl;
  std::unique_ptr<Impl> m_impl;
};

} // namespace lbm3d

#endif
