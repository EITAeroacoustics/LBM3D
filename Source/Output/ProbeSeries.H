#ifndef LBM3D_PROBE_SERIES_H_
#define LBM3D_PROBE_SERIES_H_

#include <AMReX_REAL.H>

#include <memory>
#include <iosfwd>
#include <string>
#include <vector>

namespace lbm3d {
struct SampleStorage;

class LBM3D;
struct DistributedPoints;
struct PointBuffers;
struct ProbeBatch;
namespace sample_point_detail {
struct PointPlan;
}

// Fixed-cell samples at completed coarse steps. The grid/rank plan is built
// once; only selected fields in bounded batches are gathered and written.
class ProbeSeries {
public:
  static std::string PartialOutputPath(std::string const& output_path);

  // Bind and account for each distinct input once after AA allocation.
  using Plan = sample_point_detail::PointPlan;
  static std::shared_ptr<Plan const> Bind(std::vector<LBM3D const*> levels,
                                          DistributedPoints points,
                                          SampleStorage& bytes);

  // The observer owns buffers for the lifetime of all groups.
  ProbeSeries(std::shared_ptr<Plan const> plan, PointBuffers& buffers,
              std::string const& output_path, ProbeBatch const& batch,
              std::vector<std::string> const& fields, bool protect_files);
  ~ProbeSeries();
  // Finalize the ordered groups once. The observer keeps their vector
  // stable through the last checkpoint and Finish().
  static void
  PrepareBatches(std::vector<std::unique_ptr<ProbeSeries>> const& groups);
  void AddStorage(SampleStorage& bytes) const;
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
