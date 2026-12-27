#ifndef LBM3D_BOUNDARY_PLAN_H_
#define LBM3D_BOUNDARY_PLAN_H_

#include "DeviceTable.H"
#include <D3Q19.H>
#include <AMReX_Box.H>
#include <AMReX_GpuLaunch.H>

#include <array>
#include <cstddef>
#include <limits>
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

// A one-cell shift must cross every separating face. Tangential overlap
// is only a necessary condition, so callers still clip each candidate.
inline unsigned OneStepDirections(amrex::Box const& from,
                                  amrex::Box const& to) {
  unsigned mask = (1u << d3q19::ndir) - 1;
  for (int d = 0; d < 3; ++d) {
    if (to.bigEnd(d) < from.smallEnd(d)) {
      if (to.bigEnd(d) + 1 < from.smallEnd(d))
        return 0;
      mask &= face_masks[2 * d];
    } else if (to.smallEnd(d) > from.bigEnd(d)) {
      if (to.smallEnd(d) - 1 > from.bigEnd(d))
        return 0;
      mask &= face_masks[2 * d + 1];
    }
  }
  return mask;
}

// Each rank uploads one ordered list per independent stage. The owning
// boundary retains responsibility for AA parity, dependencies and MPI fences.
template <class Job> class BoundaryPlan {
public:
  void Upload(std::vector<Job> const& jobs) { CopyToDevice(jobs, m_jobs); }

  bool empty() const { return m_jobs.empty(); }
  std::size_t size() const { return m_jobs.size(); }
  std::size_t capacity() const { return m_jobs.capacity(); }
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
  amrex::Long first_group;
  int local_box;
  Tag tag;

  amrex::Long EndGroup() const {
    return first_group + 1 + (amrex::Long(cells.numPts()) - 1) / width;
  }

  static void Append(std::vector<BoundaryGroup>& patches, amrex::Box const& box,
                     int local, Tag tag) {
    if (!box.ok())
      return;
    auto const first = patches.empty() ? 0 : patches.back().EndGroup();
    AMREX_ALWAYS_ASSERT(1 + (box.numPts() - 1) / width <=
                        std::numeric_limits<amrex::Long>::max() / width -
                            first);
    patches.push_back({amrex::BoxIndexer(box), first, local, tag});
  }
};

// Keep one indexer and tag per patch. Use direct addressing when a group
// map would cost as much as the duplicate descriptors it replaces.
template <class Tag> class BoundaryPlan<BoundaryGroup<Tag>> {
  using Patch = BoundaryGroup<Tag>;
  amrex::Gpu::DeviceVector<Patch> m_patches;
  amrex::Gpu::DeviceVector<int> m_index;

public:
  void Upload(std::vector<Patch> const& patches) {
    auto const count = patches.empty() ? std::size_t{0}
                                       : std::size_t(patches.back().EndGroup());
    if (count == patches.size()) {
      CopyToDevice(patches, m_patches);
      m_index.clear();
    } else if (patches.size() <= std::numeric_limits<int>::max() &&
               count / (sizeof(Patch) / sizeof(int)) < count - patches.size()) {
      std::vector<int> index;
      index.reserve(count);
      for (std::size_t i = 0; i < patches.size(); ++i)
        index.resize(patches[i].EndGroup(), static_cast<int>(i));
      CopyToDevice(patches, m_patches);
      CopyToDevice(index, m_index);
    } else {
      std::vector<Patch> direct;
      direct.reserve(count);
      for (auto const& patch : patches)
        direct.resize(patch.EndGroup(), patch);
      CopyToDevice(direct, m_patches);
      m_index.clear();
    }
  }

  bool empty() const { return m_patches.empty(); }
  std::size_t size() const {
    return m_index.empty() ? m_patches.size() : m_index.size();
  }
  std::size_t DeviceBytes() const {
    return m_patches.size() * sizeof(Patch) + m_index.size() * sizeof(int);
  }
  struct View {
    Patch const* patches;
    int const* index;

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE Patch const&
    operator[](amrex::Long group) const noexcept {
      return patches[index ? index[group] : group];
    }
  };
  View Groups() const {
    return {m_patches.data(), m_index.empty() ? nullptr : m_index.data()};
  }
};

template <class Tag, class F>
void SubmitCells(BoundaryPlan<BoundaryGroup<Tag>> const& plan, F const& work) {
  if (plan.empty())
    return;
  constexpr int width = BoundaryGroup<Tag>::width;
  auto const groups = plan.Groups();
  amrex::ParallelFor<width>(amrex::Long(plan.size()) * width,
                            [=] AMREX_GPU_DEVICE(amrex::Long index) noexcept {
                              auto const& group = groups[index / width];
                              auto const offset =
                                  index - group.first_group * width;
                              if (offset >= amrex::Long(group.cells.numPts()))
                                return;
                              auto const [i, j, k] = group.cells(offset);
                              work(group.local_box, group.tag, i, j, k);
                            });
}

} // namespace lbm3d::detail

#endif
