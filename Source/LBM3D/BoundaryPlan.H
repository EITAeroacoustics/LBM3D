#ifndef LBM3D_BOUNDARY_PLAN_H_
#define LBM3D_BOUNDARY_PLAN_H_

#include <AMReX_Box.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>

#include <cstddef>
#include <vector>

namespace lbm3d::detail {

// Sparse lists already have checked 32-bit slot indices. A job consumes
// one thread, preserving source, request and writer ordering.
template <class Job, class F>
void SubmitBoundaryJobs(Job const* jobs, int count, F const& work) {
  if (count)
    amrex::ParallelFor(count, [=] AMREX_GPU_DEVICE(int index) noexcept {
      work(jobs[index], index);
    });
}

// Each rank uploads one ordered list per independent stage. The owning
// boundary retains responsibility for AA parity, dependencies and MPI fences.
template <class Job> class BoundaryPlan {
public:
  void Upload(std::vector<Job> const& jobs) {
    m_jobs.resize(jobs.size());
    if (!jobs.empty())
      amrex::Gpu::copy(amrex::Gpu::hostToDevice, jobs.begin(), jobs.end(),
                       m_jobs.begin());
  }

  bool empty() const { return m_jobs.empty(); }
  std::size_t size() const { return m_jobs.size(); }
  std::size_t DeviceBytes() const { return size() * sizeof(Job); }
  Job const* data() const { return m_jobs.data(); }

  // Sparse IBM jobs own individual slots, never padded cells.
  template <class F> void Submit(F const& work) const {
    SubmitBoundaryJobs(data(), static_cast<int>(size()), work);
  }

private:
  amrex::Gpu::DeviceVector<Job> m_jobs;
};

// A disjoint patch contributes consecutive groups without a volume mask.
template <class Tag> struct BoundaryGroup {
  static constexpr int width = 128;
  amrex::BoxIndexer cells;
  amrex::Long first;
  int local_box;
  Tag tag;

  static void Append(std::vector<BoundaryGroup>& groups, amrex::Box const& box,
                     int local, Tag tag) {
    if (!box.ok())
      return;
    for (amrex::Long first = 0; first < box.numPts(); first += width)
      groups.push_back({amrex::BoxIndexer(box), first, local, tag});
  }
};

template <class Tag, class F>
void SubmitCells(BoundaryPlan<BoundaryGroup<Tag>> const& plan, F const& work) {
  if (plan.empty())
    return;
  constexpr int width = BoundaryGroup<Tag>::width;
  auto const* groups = plan.data();
  amrex::ParallelFor<width>(amrex::Long(plan.size()) * width,
                            [=] AMREX_GPU_DEVICE(amrex::Long index) noexcept {
                              auto const& group = groups[index / width];
                              auto const offset = group.first + index % width;
                              if (offset >= amrex::Long(group.cells.numPts()))
                                return;
                              auto const [i, j, k] = group.cells(offset);
                              work(group.local_box, group.tag, i, j, k);
                            });
}

} // namespace lbm3d::detail

#endif
