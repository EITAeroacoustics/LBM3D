#ifndef LBM3D_BOUNDARY_PLAN_H_
#define LBM3D_BOUNDARY_PLAN_H_

#include "DeviceTable.H"
#include <D3Q19.H>
#include <AMReX_Box.H>
#include <AMReX_GpuLaunch.H>

#include <array>
#include <cstddef>
#include <vector>

namespace lbm3d::detail {

inline amrex::Box BoundaryFace(amrex::Box domain, int face) {
  int const axis = face / 2;
  domain.setRange(axis, face % 2 ? domain.bigEnd(axis) : domain.smallEnd(axis));
  return domain;
}

inline std::array<amrex::Box, 6> BoundaryFaces(amrex::Box const& domain) {
  std::array<amrex::Box, 6> faces;
  for (int face = 0; face < 6; ++face)
    faces[face] = BoundaryFace(domain, face);
  return faces;
}

// Bit q marks a link leaving the face. The opposite face has exactly
// the inward directions, including the four diagonal links.
inline constexpr auto face_masks = [] {
  std::array<unsigned, 6> masks{};
  for (int face = 0; face < 6; ++face)
    for (int q : d3q19::outgoing_face_directions[face])
      masks[face] |= 1u << q;
  return masks;
}();

// Each rank uploads one ordered list per independent stage. The owning
// boundary retains responsibility for AA parity, dependencies and MPI fences.
template <class Job> class BoundaryPlan {
public:
  void Upload(std::vector<Job> const& jobs) { CopyToDevice(jobs, m_jobs); }

  bool empty() const { return m_jobs.empty(); }
  std::size_t size() const { return m_jobs.size(); }
  std::size_t DeviceBytes() const { return size() * sizeof(Job); }
  Job const* data() const { return m_jobs.data(); }

  // Sparse IBM jobs own individual slots, never padded cells.
  template <class F> void Submit(F const& work) const {
    auto const* jobs = data();
    if (!empty())
      amrex::ParallelFor(static_cast<int>(size()),
                         [=] AMREX_GPU_DEVICE(int index) noexcept {
                           work(jobs[index], index);
                         });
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
    amrex::BoxIndexer const indexer(box);
    for (amrex::Long first = 0; first < box.numPts(); first += width)
      groups.push_back({indexer, first, local, tag});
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
