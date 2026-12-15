#ifndef LBM3D_TESTS_WALL_RECEIVER_TRACE_H_
#define LBM3D_TESTS_WALL_RECEIVER_TRACE_H_
#include <WallFeedback.H>
#include <PopulationReserve.H>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>

namespace lbm3d::tests::wall {
// The CPU plan supplies global cell and independent facet keys, never rank
// numbers. Bind them once to the physical receiver and owned RHS orders.
// A rank writes only its own probes; shared groups are never sent per step.
class WallReceiverTrace {
  using Cell = case_io::CellIndex;
  struct Root {
    int key, row, factor;
  };
  std::vector<Root> m_groups;
  std::vector<int> m_keys, m_rows;
  std::vector<double> m_volumes;
  amrex::Gpu::DeviceVector<int> m_indices;
  amrex::Gpu::DeviceVector<double> m_base;
  std::vector<double> m_values;
  std::set<int> m_steps;
  std::ofstream m_out;

  static auto Keys(char const* path) {
    std::ifstream file(path);
    std::map<Cell, int> keys;
    Cell cell{};
    while (file >> cell[0]) {
      AMREX_ALWAYS_ASSERT(file >> cell[1] >> cell[2]);
      AMREX_ALWAYS_ASSERT(keys.emplace(cell, int(keys.size())).second);
    }
    AMREX_ALWAYS_ASSERT(file.eof() && !keys.empty());
    return keys;
  }

public:
  WallReceiverTrace(std::vector<case_io::EbBlock> const& blocks,
                    std::vector<Cell> const& factors)
      : m_out("trace." + std::to_string(amrex::ParallelDescriptor::MyProc())) {
    AMREX_ALWAYS_ASSERT(m_out.good());
    m_out << std::setprecision(17);
    std::ifstream steps("receiver.steps");
    int step;
    while (steps >> step)
      AMREX_ALWAYS_ASSERT(step > 0 && m_steps.insert(step).second);
    AMREX_ALWAYS_ASSERT(steps.eof() && !m_steps.empty());
    auto const wanted = Keys("receiver.groups");
    std::map<Cell, int> local;
    for (int i = 0; i < int(factors.size()); ++i)
      if (wanted.count(factors[i]))
        local.emplace(factors[i], i);
    int row = 0;
    for (auto const& block : blocks)
      for (auto const& g : block.responses) {
        AMREX_ALWAYS_ASSERT(g.members.size() == 1 && g.inverse.empty());
        auto const& member = g.members.front();
        auto const it = wanted.find(member.facet);
        if (it != wanted.end()) {
          m_groups.push_back({it->second, row, local.at(member.facet)});
          for (auto const& col : member.columns) {
            m_out << "P " << it->second << ' ' << col.q;
            for (auto x : col.projection)
              m_out << ' ' << x;
            m_out << '\n';
          }
        }
        ++row;
      }
  }
  template <class Receivers>
  void Bind(std::vector<Cell> const& receivers, Receivers const& geometry) {
    auto const cells = Keys("receiver.cells");
    for (int i = 0; i < int(receivers.size()); ++i) {
      auto const it = cells.find(receivers[i]);
      if (it != cells.end()) {
        m_rows.push_back(i);
        m_volumes.push_back(geometry.at(i).volume);
        m_keys.push_back(it->second);
      }
    }
    if (m_rows.empty())
      return;
    m_indices.resize(m_rows.size());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, m_rows.begin(), m_rows.end(),
                     m_indices.begin());
    m_base.resize(19 * m_rows.size());
    m_values.resize(m_base.size());
  }
  // RHS and factors belong to the old state (completed - 1). BaseMass is
  // retained until the next Prepare, just like the corrected mass below.
  void Groups(int completed, std::vector<double> const& first,
              std::vector<double> const& final,
              std::vector<double> const& rhs) {
    if (!m_steps.count(completed))
      return;
    for (auto const& g : m_groups) {
      m_out << "G " << completed << ' ' << g.key << ' ' << first.at(g.factor)
            << ' ' << final.at(g.factor);
      for (int d = 0; d < 3; ++d)
        m_out << ' ' << rhs.at(3 * g.row + d);
      m_out << '\n';
    }
  }
  void Cells(int completed, ibm::WallFeedback const& fb,
             std::vector<double> const& corrected,
             std::vector<double> const& observed) {
    if (!m_steps.count(completed) || m_rows.empty())
      return;
    auto const* mass = fb.BaseMass().data();
    auto const* ids = m_indices.data();
    auto* dest = m_base.data();
    amrex::ParallelFor(static_cast<amrex::Long>(m_base.size()),
                       [=] AMREX_GPU_DEVICE(amrex::Long k) noexcept {
                         dest[k] = mass[19L * ids[k / 19] + k % 19];
                       });
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, m_base.begin(), m_base.end(),
                     m_values.begin());
    for (std::size_t j = 0; j < m_rows.size(); ++j) {
      auto const i = m_rows[j];
      auto const volume = m_volumes[j];
      m_out << "R " << completed << ' ' << m_keys[j] << ' ' << volume;
      for (int q = 0; q < 19; ++q) {
        double const base = m_values[19 * j + q];
        double const w = d3q19::weight_numerators[q] / 36.;
        m_out << ' ' << base << ' ' << AvailableMass(base, volume, w) << ' '
              << corrected[19L * i + q] << ' ' << observed[19L * i + q];
      }
      m_out << '\n';
    }
  }
  void Close() {
    m_out.close();
    AMREX_ALWAYS_ASSERT(m_out.good());
  }
};
} // namespace lbm3d::tests::wall
#endif
