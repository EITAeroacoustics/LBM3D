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
// input order within each box. Only counts and one local index per job are
// needed before materializing the single contiguous upload.
class LocalBoxJobs {
  DistributionFab const& m_field;
  grid::CellLookup m_lookup;
  std::vector<int> m_local, m_cursor;

public:
  LocalBoxJobs(DistributionFab const& field, std::size_t size)
      : m_field(field), m_lookup(field.boxArray()) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        size <= std::size_t(std::numeric_limits<int>::max()),
        "Too many local IBM jobs for 32-bit GPU indices.");
    if (size) {
      auto const& ids = field.IndexArray();
      AMREX_ASSERT(std::is_sorted(ids.begin(), ids.end()));
      m_cursor.resize(ids.size());
      m_local.reserve(size);
    }
  }

  // A routed grid belongs to this plan only. Validate its cell and owner
  // directly. Standalone jobs and incoming-only cells still need Find.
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

  // Invoke build in input order so implicit requests retain first-use IDs.
  template <class Job, class Build>
  std::size_t Upload(lbm3d::detail::BoundaryPlan<Job>& plan, Build build) {
    int first = 0;
    std::size_t boxes = 0;
    for (int& count : m_cursor) {
      int const n = count;
      boxes += n != 0;
      count = first;
      first += n;
    }
    std::vector<Job> jobs(m_local.size());
    for (std::size_t i = 0; i < m_local.size(); ++i) {
      int const local = m_local[i];
      build(jobs[m_cursor[local]++], i, local);
    }
    plan.Upload(jobs);
    return boxes;
  }
};

} // namespace lbm3d::ibm::detail
#endif
