#ifndef LBM3D_TESTS_WALL_LIMIT_BANDS_H_
#define LBM3D_TESTS_WALL_LIMIT_BANDS_H_

#include "WallReadback.H"
#include <AMReX_ParallelDescriptor.H>
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>

namespace lbm3d::tests::wall {
// For uncoupled responses, one owned root represents exactly one facet.
// Precompute bands from the EB2 fluid-facing normal, never the sampling
// point. Replicated guard columns must not enter the area or group counts.
class WallLimitBands {
  static constexpr int bins = 20, batch = 8;
  enum Field {
    Groups,
    Limited,
    Incident,
    Receiver,
    Both,
    Small,
    Tiny,
    Area,
    ClippedArea,
    Requested,
    Withheld,
    Fields
  };
  struct Entry {
    int group, band;
    double area;
  };
  std::vector<Entry> m_entries;
  double m_small;
  int m_next = 0, m_start = 0;
  std::vector<double> m_sums, m_minima;

public:
  WallLimitBands(std::vector<case_io::EbBlock> const& blocks,
                 std::vector<case_io::CellIndex> const& roots, double dx)
      : m_small(dx * dx * std::sqrt(std::numeric_limits<double>::epsilon())),
        m_sums(batch * bins * Fields), m_minima(batch * bins, 1.) {
    std::map<case_io::CellIndex, int> index;
    for (int i = 0; i < static_cast<int>(roots.size()); ++i)
      AMREX_ALWAYS_ASSERT(index.emplace(roots[i], i).second);
    std::map<case_io::CellIndex, Entry> facets;
    for (auto const& block : blocks) {
      for (auto const& group : block.responses)
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            group.members.size() == 1,
            "test.wall_bands requires one facet per response group.");
    }
    for (auto const& block : blocks)
      for (auto const& s : block.stencils) {
        // Stencil normals point into the solid. Cosine edges are -1:0.1:1.
        int const band =
            std::clamp(int((1. - s.normal[0]) * (bins / 2)), 0, bins - 1);
        // The package stores A/h^2. Both totals and the small-face diagnostic
        // here use physical areas, as in the independent shear replay.
        AMREX_ALWAYS_ASSERT(facets
                                .emplace(s.facet, Entry{index.at(s.facet), band,
                                                        s.area * dx * dx})
                                .second);
      }
    for (auto const& block : blocks)
      for (auto const& group : block.responses) {
        auto const& cell = group.members.front().facet;
        m_entries.push_back(facets.at(cell));
        facets.erase(cell);
      }
    AMREX_ALWAYS_ASSERT(facets.empty());
  }

  void Record(int step, std::vector<double> const& first,
              std::vector<double> const& final,
              std::vector<double> const& rhs) {
    AMREX_ALWAYS_ASSERT(step == m_next && rhs.size() == 3 * m_entries.size());
    for (std::size_t i = 0; i < m_entries.size(); ++i) {
      auto const& e = m_entries[i];
      int const slot = (step - m_start) * bins + e.band;
      auto* values = m_sums.data() + slot * Fields;
      double const a = first.at(e.group), f = final.at(e.group);
      AMREX_ALWAYS_ASSERT(f > 0. && f <= a && a <= 1.);
      double const r = std::hypot(rhs[3 * i], rhs[3 * i + 1], rhs[3 * i + 2]);
      values[Groups]++;
      values[Small] += e.area < m_small;
      values[Area] += e.area;
      values[Requested] += r;
      if (f < 1.) {
        values[Limited]++;
        values[Incident] += a < 1.;
        values[Receiver] += f < a;
        values[Both] += a < 1. && f < a;
        values[Tiny] += e.area < m_small;
        values[ClippedArea] += e.area;
        values[Withheld] += (1. - f) * r;
        m_minima[slot] = std::min(m_minima[slot], f);
      }
    }
    if (++m_next - m_start == batch)
      Flush();
  }

  void Flush() {
    namespace mpi = amrex::ParallelDescriptor;
    int const n = (m_next - m_start) * bins;
    if (!n)
      return;
    mpi::ReduceRealSum(m_sums.data(), n * Fields, mpi::IOProcessorNumber());
    mpi::ReduceRealMin(m_minima.data(), n, mpi::IOProcessorNumber());
    if (mpi::IOProcessor())
      for (int j = 0; j < n; ++j) {
        auto const* v = m_sums.data() + j * Fields;
        amrex::Print() << std::setprecision(17)
                       << "WALL_BAND fine=" << (m_start + j / bins + 1)
                       << " bin=" << j % bins << " groups=" << v[Groups]
                       << " limited=" << v[Limited]
                       << " incident=" << v[Incident]
                       << " receiver=" << v[Receiver] << " both=" << v[Both]
                       << " small=" << v[Small] << " tiny=" << v[Tiny]
                       << " area=" << v[Area]
                       << " clipped_area=" << v[ClippedArea]
                       << " requested=" << v[Requested]
                       << " withheld=" << v[Withheld]
                       << " minimum=" << m_minima[j] << '\n';
      }
    m_start = m_next;
    std::fill(m_sums.begin(), m_sums.end(), 0.);
    std::fill(m_minima.begin(), m_minima.end(), 1.);
  }
};
} // namespace lbm3d::tests::wall
#endif
