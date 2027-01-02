#ifndef LBM3D_IBM_LOCAL_BOX_JOBS_H_
#define LBM3D_IBM_LOCAL_BOX_JOBS_H_

#include <BoundaryPlan.H>
#include <Distribution.H>
#include <GridQuery.H>
#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <vector>

namespace lbm3d::ibm::detail {

// Build once per rank. Group by AMReX's sorted local FAB indices, preserving
// input order within each box by default. Store one index per group of jobs at
// the same cell and replay group boundaries from the input on upload.
class LocalBoxJobs {
  DistributionFab const& m_field;
  grid::CellLookup m_lookup;
  std::vector<int> m_local, m_cursor, m_first;

public:
  LocalBoxJobs(DistributionFab const& field, std::size_t size)
      : LocalBoxJobs(field, size, size) {}

  LocalBoxJobs(DistributionFab const& field, std::size_t size,
               std::size_t groups)
      : m_field(field), m_lookup(field.boxArray()) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        size <= std::size_t(std::numeric_limits<int>::max()),
        "Too many local IBM jobs for 32-bit GPU indices.");
    if (size) {
      auto const& ids = field.IndexArray();
      AMREX_ASSERT(std::is_sorted(ids.begin(), ids.end()));
      m_cursor.resize(ids.size());
      m_local.reserve(groups);
    }
  }

  // A routed grid belongs to this plan only. Validate its cell and owner
  // directly. Standalone jobs without routed grid IDs still need Find.
  bool Add(std::array<int, 3> const& cell, int grid = -1) {
    AMREX_ASSERT(m_local.size() < m_local.capacity());
    if (grid != -1 &&
        (grid < 0 || grid >= m_field.boxArray().size() ||
         !m_field.boxArray()[grid].contains(amrex::IntVect(cell))))
      return false;
    int const id = grid == -1 ? m_lookup.Find(cell) : grid;
    if (id < 0 ||
        m_field.DistributionMap()[id] != amrex::ParallelDescriptor::MyProc())
      return false;
    int const local =
        !m_local.empty() && m_field.IndexArray()[m_local.back()] == id
            ? m_local.back()
            : m_field.localindex(id);
    AMREX_ALWAYS_ASSERT(local >= 0);
    m_local.push_back(local);
    ++m_cursor[local];
    return true;
  }

  void RepeatCell() {
    AMREX_ASSERT(!m_local.empty());
    ++m_cursor[m_local.back()];
  }

  // Reorder complete groups on the host before either device upload.
  // IntVect compares z, y, x, so consecutive x slots stay close in a FAB.
  template <class CellAt> void OrderByCell(std::size_t size, CellAt cell) {
    struct Group {
      amrex::IntVect cell;
      int index, count;
    };
    std::vector<Group> groups;
    groups.reserve(m_local.size());
    for (std::size_t i = 0; i < size; ++i) {
      if (!i || cell(i) != cell(i - 1))
        groups.push_back({amrex::IntVect(cell(i)), int(groups.size()), 0});
      ++groups.back().count;
    }
    AMREX_ALWAYS_ASSERT(groups.size() == m_local.size());
    std::sort(groups.begin(), groups.end(),
              [](auto const& a, auto const& b) { return a.cell < b.cell; });
    std::vector<int> next(m_cursor.size());
    for (std::size_t i = 1; i < next.size(); ++i)
      next[i] = next[i - 1] + m_cursor[i - 1];
    m_first.resize(groups.size());
    for (auto const& g : groups) {
      auto& slot = next[m_local[g.index]];
      m_first[g.index] = slot;
      slot += g.count;
    }
  }

  template <class Job, class Build>
  std::size_t Upload(lbm3d::detail::BoundaryPlan<Job>& plan, Build build) {
    return Upload(plan, [](std::size_t) { return true; }, build);
  }

  // Invoke build in input order so implicit requests retain first-use IDs.
  template <class Job, class StartsCell, class Build>
  std::size_t Upload(lbm3d::detail::BoundaryPlan<Job>& plan,
                     StartsCell starts_cell, Build build) {
    int first = 0;
    std::size_t boxes = 0;
    for (int& count : m_cursor) {
      int const n = count;
      boxes += n != 0;
      count = first;
      first += n;
    }
    std::vector<Job> jobs(static_cast<std::size_t>(first));
    std::size_t group = 0;
    int local = -1, slot = 0;
    for (std::size_t i = 0; i < jobs.size(); ++i) {
      if (starts_cell(i)) {
        AMREX_ASSERT(group < m_local.size());
        local = m_local[group];
        slot = m_first.empty() ? m_cursor[local] : m_first[group];
        ++group;
      }
      AMREX_ASSERT(local >= 0);
      build(jobs[slot++], i, local);
      ++m_cursor[local];
    }
    AMREX_ASSERT(group == m_local.size());
    plan.Upload(jobs);
    return boxes;
  }

  // Build both tables from one binding. The first upload releases its host
  // jobs before the second starts. Each cursor now points past its last job.
  template <class First, class Second, class StartsCell, class BuildFirst,
            class BuildSecond>
  std::size_t UploadPair(lbm3d::detail::BoundaryPlan<First>& first,
                         lbm3d::detail::BoundaryPlan<Second>& second,
                         StartsCell starts_cell, BuildFirst build_first,
                         BuildSecond build_second) {
    auto const boxes = Upload(first, starts_cell, build_first);
    // Recover counts from exclusive ends, including empty local FABs.
    for (auto i = m_cursor.size(); i > 1; --i)
      m_cursor[i - 1] -= m_cursor[i - 2];
    Upload(second, starts_cell, build_second);
    return boxes;
  }
};

} // namespace lbm3d::ibm::detail
#endif
