#ifndef LBM3D_WALL_GROUP_EXCHANGE_AUDIT_H_
#define LBM3D_WALL_GROUP_EXCHANGE_AUDIT_H_
#include "WallReturnGuard.H"
#include <AMReX_Print.H>

namespace lbm3d::tests {
// Synthetic groups isolate the solver's actual peer plan. Geometry and the
// contact constraints themselves are checked by the full EB2 contract.
class GroupAudit : public ibm::WallReturnGuard {
public:
  using WallReturnGuard::WallReturnGuard;
  auto const& Plan() const { return m_plan; }
};

inline void CheckGroupExchange() {
  namespace mpi = amrex::ParallelDescriptor;
  int const ranks = mpi::NProcs(), rank = mpi::MyProc();
  AMREX_ALWAYS_ASSERT(ranks <= 8);
  constexpr int rows = 48;
  amrex::BoxArray boxes(
      amrex::Box(amrex::IntVect(0), amrex::IntVect(ranks - 1, rows - 1, 0)));
  boxes.maxSize(amrex::IntVect(1, rows, 1));
  amrex::Vector<int> owners(ranks);
  for (int i = 0; i < ranks; ++i)
    owners[i] = boxes[i].smallEnd(0);
  amrex::DistributionMapping mapping(owners);
  for (int active = 1; active <= ranks; ++active) {
    std::vector<case_io::EbBlock> blocks;
    if (rank < active) {
      blocks.emplace_back();
      blocks.back().wall_guard = true;
    }
    // Some roots see no local contact. Reverse row order on alternate
    // ranks so matching by a local factor index cannot pass accidentally.
    auto width = [=](int row) { return 1 + (row / 2) % active; };
    auto owner = [&](int row) {
      return row % 2 ? active - 1 : (row / 2) % width(row);
    };
    amrex::Long expected_first = 0, expected_reply = 0;
    for (int i = 0; i < rows; ++i) {
      int const row = rank % 2 ? rows - 1 - i : i;
      int const count = width(row);
      int const participants = count + int(owner(row) >= count);
      if (participants <= 4)
        expected_first += count * (participants - 1);
      else {
        expected_first += participants - 1;
        expected_reply += participants - 1;
      }
      if (rank >= count)
        continue;
      auto& cell = blocks[0].sources.emplace_back();
      cell.source = {rank, row, 0};
      auto& guard = cell.guards.emplace_back();
      guard.q = 1;
      guard.contacts.push_back(
          -case_io::WallFacetCode({owner(row) - rank, 0, 0}));
    }
    GroupAudit audit(blocks, 1, boxes, mapping);
    auto const& plan = audit.Plan();
    amrex::Long edges[]{amrex::Long(plan.first.send.indices.size()),
                        amrex::Long(plan.reply.send.indices.size())};
    mpi::ReduceLongSum(edges, 2);
    AMREX_ALWAYS_ASSERT(edges[0] == expected_first &&
                        edges[1] == expected_reply);
    auto const& groups = audit.Groups();
    int expected = 0;
    for (int row = 0; row < rows; ++row)
      expected += int(rank < width(row) || rank == owner(row));
    AMREX_ALWAYS_ASSERT(int(groups.size()) == expected);
    std::vector<double> host(groups.size());
    amrex::Gpu::DeviceVector<double> device(groups.size());
    for (int mode : {0, 1, 2, 3, 4, 0}) {
      auto factor = [=](int row, int peer) {
        if (mode == 0 || (mode == 2 && (row + peer) % 7) ||
            (mode == 3 && peer % 2 == 0))
          return 1.;
        if (mode == 4)
          return peer == width(row) - 1 ? 0. : 1.;
        return (1 + row * 8 + (peer + row) % 8) / 512.;
      };
      for (std::size_t i = 0; i < host.size(); ++i) {
        int const row = groups[i][1];
        host[i] = rank < width(row) ? factor(row, rank) : 1.;
      }
      if (!host.empty())
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, host.begin(), host.end(),
                         device.begin());
      audit.ReduceGroups(device.data());
      if (!host.empty())
        amrex::Gpu::copy(amrex::Gpu::deviceToHost, device.begin(), device.end(),
                         host.begin());
      for (std::size_t i = 0; i < host.size(); ++i) {
        int const row = groups[i][1];
        double minimum = 1.;
        for (int peer = 0; peer < width(row); ++peer)
          minimum = std::min(minimum, factor(row, peer));
        AMREX_ALWAYS_ASSERT(host[i] == minimum);
      }
    }
    amrex::Print() << "group_exchange ranks=" << ranks << " active=" << active
                   << " first=" << edges[0] << " reply=" << edges[1]
                   << " passed\n";
  }
}
} // namespace lbm3d::tests
#endif
