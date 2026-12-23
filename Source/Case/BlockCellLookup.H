#ifndef LBM3D_BLOCK_CELL_LOOKUP_H_
#define LBM3D_BLOCK_CELL_LOOKUP_H_

#include "GridQuery.H"
#include <array>

namespace lbm3d::grid {
// One fixed, disjoint layout per pass. Rebinding the source box preserves
// the fallback lookup's last hit and scratch storage across blocks.
class BlockCellLookup {
  amrex::BoxArray const& m_boxes;
  CellLookup m_outside;
  amrex::Box m_home;
  int m_home_id = -1;

public:
  explicit BlockCellLookup(amrex::BoxArray const& boxes)
      : m_boxes(boxes), m_outside(boxes) {}

  void Bind(int hint) {
    m_home_id = hint >= 0 && hint < m_boxes.size() ? hint : -1;
    if (m_home_id >= 0)
      m_home = m_boxes[m_home_id];
  }

  int Find(std::array<int, 3> const& cell) {
    amrex::IntVect const iv(cell);
    return m_home_id >= 0 && m_home.contains(iv) ? m_home_id
                                                 : m_outside.Find(iv);
  }

  int FindOwner(std::array<int, 3> const& cell,
                amrex::DistributionMapping const& mapping) {
    int const id = Find(cell);
    return id < 0 ? -1 : mapping[id];
  }
};
} // namespace lbm3d::grid
#endif
