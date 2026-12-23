#ifndef LBM3D_IBM_REFLECTED_SAMPLE_INDEX_H_
#define LBM3D_IBM_REFLECTED_SAMPLE_INDEX_H_

#include <ReflectedTransportData.H>
#include <algorithm>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace lbm3d::ibm::detail {

// Borrow the gather's sorted cells during initialization. Direct callers can
// supply any order. Sort only their indices and keep the first equal slot.
class ReflectedSampleIndex {
  using Cell = case_io::CellIndex;
  std::span<Cell const> m_cells;
  std::vector<int> m_order;

public:
  explicit ReflectedSampleIndex(std::vector<Cell> const& cells)
      : m_cells(cells) {
    if (cells.size() > std::size_t(std::numeric_limits<int>::max()))
      throw std::invalid_argument(
          "Reflected population plan exceeds GPU index range.");
    if (!std::is_sorted(cells.begin(), cells.end())) {
      m_order.resize(cells.size());
      std::iota(m_order.begin(), m_order.end(), 0);
      std::sort(m_order.begin(), m_order.end(), [&](int a, int b) {
        return cells[a] == cells[b] ? a < b : cells[a] < cells[b];
      });
    }
  }

  std::size_t size() const { return m_cells.size(); }

  bool Unique() const {
    if (m_order.empty())
      return std::adjacent_find(m_cells.begin(), m_cells.end()) ==
             m_cells.end();
    return std::adjacent_find(m_order.begin(), m_order.end(),
                              [&](int a, int b) {
                                return m_cells[a] == m_cells[b];
                              }) == m_order.end();
  }

  int Find(Cell const& cell) const {
    if (m_order.empty()) {
      auto it = std::lower_bound(m_cells.begin(), m_cells.end(), cell);
      return it != m_cells.end() && *it == cell ? int(it - m_cells.begin())
                                                : -1;
    }
    auto it = std::lower_bound(
        m_order.begin(), m_order.end(), cell,
        [&](int i, Cell const& key) { return m_cells[i] < key; });
    return it != m_order.end() && m_cells[*it] == cell ? *it : -1;
  }
};

} // namespace lbm3d::ibm::detail
#endif
