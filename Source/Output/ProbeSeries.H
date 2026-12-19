#ifndef LBM3D_PROBE_SERIES_H_
#define LBM3D_PROBE_SERIES_H_

#include <AMReX_REAL.H>

#include <memory>
#include <iosfwd>
#include <string>
#include <vector>

namespace lbm3d {

class LBM3D;
namespace sample_point_detail {
struct DistributedPoints;
struct PointBuffers;
} // namespace sample_point_detail

// Fixed-cell samples at completed coarse steps. The grid/rank plan is built
// once; only selected fields in bounded batches are gathered and written.
class ProbeSeries {
public:
  static std::string PartialOutputPath(std::string const& output_path);

  // The observer owns buffers for the lifetime of all groups.
  ProbeSeries(std::vector<LBM3D const*> levels,
              sample_point_detail::DistributedPoints points,
              sample_point_detail::PointBuffers& buffers,
              std::string const& output_path, int interval_steps,
              std::vector<std::string> const& fields, bool protect_files);
  ~ProbeSeries();
  static void
  RecordCoarseStep(std::vector<std::unique_ptr<ProbeSeries>> const& groups,
                   int coarse_step, amrex::Real coarse_dt);
  // Collectively drain samples. Only the I/O rank writes the committed CSV
  // prefix length, so a restart can discard any later, uncommitted rows.
  void FlushCheckpoint(std::ostream& index, std::string const& group);
  void Finish();

private:
  struct Impl;
  std::unique_ptr<Impl> m_impl;
};

} // namespace lbm3d

#endif
