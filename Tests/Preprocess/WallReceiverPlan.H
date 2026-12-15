#ifndef LBM3D_TESTS_WALL_RECEIVER_PLAN_H_
#define LBM3D_TESTS_WALL_RECEIVER_PLAN_H_
#include <EbPackage.H>
#include <AMReX_ParallelDescriptor.H>
#include <fstream>
#include <iomanip>
#include <set>

namespace lbm3d::tests {
// Sparse D48 diagnostic only. Each V23 center is visited on its owner. Keep
// receiver -> center and center -> deposit separate: multiplying these lists
// would repeat each deposit for every receiving cell. No rank ID in the keys.
inline void WriteReceiverPlan(std::vector<case_io::EbBlock> const& blocks,
                              int n) {
  using Cell = case_io::CellIndex;
  std::ifstream cells("receiver.cells");
  std::set<Cell> wanted;
  Cell cell{};
  while (cells >> cell[0]) {
    AMREX_ALWAYS_ASSERT(cells >> cell[1] >> cell[2]);
    AMREX_ALWAYS_ASSERT(wanted.insert(cell).second);
  }
  AMREX_ALWAYS_ASSERT(cells.eof() && !wanted.empty());
  std::ofstream file("links." +
                     std::to_string(amrex::ParallelDescriptor::MyProc()));
  AMREX_ALWAYS_ASSERT(file.good());
  file << std::setprecision(17);
  auto triple = [&](auto const& v) {
    file << ' ' << v[0] << ' ' << v[1] << ' ' << v[2];
  };
  for (auto const& block : blocks) {
    AMREX_ALWAYS_ASSERT(block.wall_sampling);
    for (auto const& group : block.responses)
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          group.members.size() == 1 && group.inverse.empty(),
          "The D48 receiver audit requires independent response groups.");
    for (auto const& row : block.spin) {
      bool touched = false;
      for (auto const& link : row.links) {
        if (!wanted.count(link.receiver))
          continue;
        file << "L";
        triple(link.receiver);
        triple(row.center);
        file << ' ' << link.volume << ' ' << link.norm;
        for (auto const& axis : link.transfer)
          triple(axis);
        file << '\n';
        touched = true;
      }
      if (!touched)
        continue;
      // Single reflection: incident q is the column key, outgoing -q
      // deposits directly only at row.center. Other links transmit spin.
      AMREX_ALWAYS_ASSERT(row.returns.empty());
      for (auto const& d : row.deposits) {
        AMREX_ALWAYS_ASSERT(d.code > 0);
        file << "D";
        triple(row.center);
        triple(case_io::WallFacetCell(row.center, n, d.code));
        file << ' ' << d.q << ' ' << d.volume << ' ' << d.angular_norm;
        triple(d.offset);
        file << '\n';
      }
    }
  }
  file.close();
  AMREX_ALWAYS_ASSERT(file.good());
}
} // namespace lbm3d::tests
#endif
