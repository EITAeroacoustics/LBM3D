#ifndef LBM3D_FINE_INTERFACE_EXCHANGE_H_
#define LBM3D_FINE_INTERFACE_EXCHANGE_H_

#include <Distribution.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_IntVect.H>

#include <vector>

namespace lbm3d::detail {

// A is a valid fine cell, B=A+e_q is in the exterior shell. The first
// substep also needs C=B+e_q, which can belong to a different shell FAB
// or be a valid fine cell across a one-cell gap.
enum class FineTransfer {
  Snapshot,
  HalfIncoming,
  FullIncoming,
  SecondOutgoing,
  CoarseSnapshot,
  ShiftedRestriction
};

class FineInterfaceExchange {
public:
  // The layout and distribution mapping of all arrays must remain fixed.
  FineInterfaceExchange(DistributionFab const& level,
                        DistributionFab const& shell,
                        DistributionFab const& parent,
                        DistributionFab const& coarse_shell);
  void Transfer(FineTransfer phase, DistributionFab& level,
                DistributionFab& shell);

  // The pinned buffers have the same lengths as their device counterparts.
  std::size_t BufferBytesPerMemorySpace() const {
    return (m_send.size() + m_receive.size()) * sizeof(Population);
  }

  // A tile covers a contiguous part of a rectangular B region in x-fast order.
  static constexpr int tile_size = 64;
  struct Tile {
    amrex::Long offset, first;
    int lo[3], nx, ny, count;
    int level_box, shell_box, q;
    bool reentry;

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE amrex::IntVect
    Cell(int lane) const noexcept {
      amrex::Long const cell = first + lane;
      amrex::Long const row = cell / nx;
      return amrex::IntVect(AMREX_D_DECL(lo[0] + int(cell % nx),
                                         lo[1] + int(row % ny),
                                         lo[2] + int(row / ny)));
    }
  };

  // Each B on this rank has exactly one entry per crossing direction,
  // whether A belongs to the same rank or a peer. The plan owns both spans.
  struct IncomingTiles {
    Tile const* local;
    Tile const* remote;
    amrex::Long local_count, count;
  };

  IncomingTiles Incoming() const noexcept {
    auto const& local = m_crossing.local.tiles;
    auto const& remote = m_crossing.to_shell.tiles;
    auto const count = static_cast<amrex::Long>(local.size());
    return {local.data(), remote.data(), count,
            count + static_cast<amrex::Long>(remote.size())};
  }

private:
  struct Peer {
    int rank;
    amrex::Long offset, count;
  };
  struct Batch {
    amrex::Gpu::DeviceVector<Tile> tiles;
    std::vector<Peer> peers;
    amrex::Long size = 0;
  };
  struct Plan {
    Batch local, from_level, to_shell;
  };

  amrex::Long m_shell_cells = 0;
  Plan m_snapshot, m_crossing, m_coarse, m_shifted;
  amrex::Gpu::DeviceVector<Population> m_send, m_receive;
  amrex::Gpu::PinnedVector<Population> m_host_send, m_host_receive;
  std::vector<amrex::ParallelDescriptor::Message> m_requests;
};

} // namespace lbm3d::detail
#endif
