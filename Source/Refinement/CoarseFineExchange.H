#ifndef LBM3D_COARSE_FINE_EXCHANGE_H_
#define LBM3D_COARSE_FINE_EXCHANGE_H_

#include <PopulationMessages.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_IntVect.H>
#include <AMReX_Vector.H>

#include <optional>
#include <vector>

namespace lbm3d::detail {

// Each lane owns its destination slots. CPU workers join before the next
// transfer or MPI call. CUDA retains the launch width chosen by each kernel.
template <int Width, class F> void TransferFor(amrex::Long n, F const& work) {
#ifdef AMREX_USE_GPU
  amrex::ParallelFor<Width>(n, work);
#else
  amrex::ParallelForOMP(n, work);
#endif
}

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

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE bool
IsIncoming(FineTransfer phase) noexcept {
  return phase == FineTransfer::HalfIncoming ||
         phase == FineTransfer::FullIncoming;
}
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE bool
ToLevel(FineTransfer phase) noexcept {
  return IsIncoming(phase) || phase == FineTransfer::ShiftedRestriction;
}

// Only moving directions cross the fine boundary. Tiles, AA slots and
// both parent fields retain their physical D3Q19 direction numbers.
inline constexpr int fine_stage_components = d3q19::ndir - 1;
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr int
FineStageComponent(int q) noexcept {
  return q - 1;
}

class CoarseFineExchange {
public:
  // A present list contains all remote fine origins touching local shells,
  // possibly repeated. Use the fine layout directly if absent.
  using RemoteOrigins = std::optional<amrex::Vector<int>>;

  // The layout and distribution mapping of all arrays must remain fixed.
  CoarseFineExchange(DistributionFab const& level, DistributionFab const& shell,
                     DistributionFab const& parent,
                     DistributionFab const& coarse_shell,
                     PopulationStaging* workspace = nullptr,
                     RemoteOrigins origins = std::nullopt);
  void Transfer(FineTransfer phase, DistributionFab& level,
                DistributionFab& shell);

  ArrayCapacity StagingCapacity() const { return m_staging.Capacity(); }
  std::size_t DeviceBytes() const { return m_staging.DeviceBytes(); }
  std::size_t PinnedBytes() const { return m_staging.PinnedBytes(); }
  std::size_t PlanDeviceBytes() const {
    std::size_t count = 0;
    for (auto const* plan : {&m_snapshot, &m_crossing, &m_coarse, &m_shifted})
      count += plan->local.tiles.size() + plan->from_level.tiles.size() +
               plan->to_shell.tiles.size();
    return count * sizeof(Tile);
  }

  // A tile covers a contiguous part of a rectangular B region in x-fast order.
  static constexpr int tile_size = 64;
  struct Tile {
    amrex::Long offset, first;
    int lo[3], nx, ny;
    int level_box, shell_box;
    // Fixed D3Q19 metadata. One direction per tile, independent of AA phase.
    static_assert(tile_size > 0 && tile_size <= 255);
    unsigned char count, q, opposite, link;

    // Bias each displacement (-1..1) into two bits. Bit 6 marks reentry.
    static constexpr unsigned char EncodeLink(int x, int y, int z,
                                              bool reentry) noexcept {
      return static_cast<unsigned char>((x + 1) | ((y + 1) << 2) |
                                        ((z + 1) << 4) | (int(reentry) << 6));
    }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr int
    Delta(int axis) const noexcept {
      return ((link >> (axis * 2)) & 3) - 1;
    }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr bool
    Reentry() const noexcept {
      return (link & 64) != 0;
    }

    AMREX_GPU_DEVICE AMREX_FORCE_INLINE amrex::IntVect
    Cell(int lane) const noexcept {
      amrex::Long const cell = first + lane;
      amrex::Long const row = cell / nx;
      return amrex::IntVect(AMREX_D_DECL(lo[0] + int(cell % nx),
                                         lo[1] + int(row % ny),
                                         lo[2] + int(row / ny)));
    }
  };

  static_assert(sizeof(Tile) == 48);

  // Each B on this rank has exactly one entry per crossing direction,
  // whether A belongs to the same rank or a peer. The plan owns both spans.
  struct IncomingTiles {
    Tile const* local;
    Tile const* remote;
    amrex::Long local_count, count;
  };

  // Interpolation writes remote results directly in peer order. The
  // next Transfer consumes this range before any device unpack.
  Population* IncomingBuffer() { return m_staging.Active().device.data(); }

  IncomingTiles Incoming() const noexcept {
    auto const& local = m_crossing.local.tiles;
    auto const& remote = m_crossing.to_shell.tiles;
    auto const count = static_cast<amrex::Long>(local.size());
    return {local.data(), remote.data(), count,
            count + static_cast<amrex::Long>(remote.size())};
  }

private:
  struct Batch {
    amrex::Gpu::DeviceVector<Tile> tiles;
    PopulationMessages peers;
    amrex::Long size = 0;
  };
  struct Plan {
    Batch local, from_level, to_shell;
  };

  amrex::Long m_shell_cells = 0;
  Plan m_snapshot, m_crossing, m_coarse, m_shifted;
  PopulationStaging m_staging;
  std::vector<amrex::ParallelDescriptor::Message> m_requests;
};

} // namespace lbm3d::detail
#endif
