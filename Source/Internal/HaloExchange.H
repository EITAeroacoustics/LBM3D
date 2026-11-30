#ifndef LBM3D_HALO_EXCHANGE_H_
#define LBM3D_HALO_EXCHANGE_H_

#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Periodicity.H>

#include "Distribution.H"

#include <vector>

namespace lbm3d::detail {

enum class HaloOperation {
  ForwardPack,
  ForwardLocal,
  ForwardUnpack,
  ReversePack,
  ReverseLocal,
  ReverseUnpack
};

struct HaloExchangeTag {
  // Forward AMReX tag endpoints. Reverse AA reads dst and writes src.
  // MPI buffers contain only stored populations.
  amrex::Array4<Population> src;
  amrex::Array4<Population> dst;
  // Index of this segment in both the launch range and packed MPI buffer.
  amrex::Long offset = 0;
  int lo[3]{};
  int len[3]{};
  int shift[3]{};
  int q = 0;
};

} // namespace lbm3d::detail

namespace lbm3d {

// Exchange only the populations read across each interface. The destination
// still has one ghost cell, but each face or edge carries only its needed q.
// Both ranks derive face orientation and q from AMReX FillBoundary geometry
// and the fixed D3Q19 stencil; no direction or normal is sent over MPI.
class HaloExchange {
public:
  // Cached Array4 views require f to remain defined for this exchanger's life.
  HaloExchange(DistributionFab& f, amrex::Periodicity const& periodicity);

  void Fill();
  void ScatterAA();

private:
  enum class TagUsage { Local, Send, Receive };

  struct Segment {
    amrex::FabArrayBase::CopyComTag tag;
    amrex::Box box;
    int q = 0;
    amrex::Long offset = 0;
  };

  struct Peer {
    int rank = -1;
    amrex::Long offset = 0;
    amrex::Long count = 0;
  };

  // Built once from the grid layout; exchange calls only read this plan.
  struct Plan {
    bool serial_local = false;
    bool serial_recv = false;
    bool reverse_local_separate = false;
    amrex::Long send_count = 0;
    amrex::Long recv_count = 0;
    std::vector<Segment> local;
    std::vector<Segment> reverse_local;
    std::vector<Segment> send;
    std::vector<Segment> recv;
    std::vector<Peer> send_peers;
    std::vector<Peer> recv_peers;
    amrex::Gpu::DeviceVector<lbm3d::detail::HaloExchangeTag> local_tags;
    amrex::Gpu::DeviceVector<lbm3d::detail::HaloExchangeTag> reverse_local_tags;
    amrex::Gpu::DeviceVector<lbm3d::detail::HaloExchangeTag> send_tags;
    amrex::Gpu::DeviceVector<lbm3d::detail::HaloExchangeTag> recv_tags;
  };

  static void BuildPlan(Plan& plan, DistributionFab& f,
                        amrex::Periodicity const& periodicity);

  static void PrepareTags(
      DistributionFab& f, std::vector<Segment> const& segments,
      amrex::Gpu::DeviceVector<lbm3d::detail::HaloExchangeTag>& device_tags,
      TagUsage usage);
  static void
  CopySegments(std::vector<Segment> const& segments,
               amrex::Gpu::DeviceVector<lbm3d::detail::HaloExchangeTag> const&
                   device_tags,
               Population* buffer, lbm3d::detail::HaloOperation operation,
               bool serial);

  static void AddTag(std::vector<Segment>& segments,
                     amrex::FabArrayBase::CopyComTag const& tag,
                     amrex::Box const& dst_valid, amrex::Long& count);

  void Exchange(bool reverse);

  Plan m_plan;
  amrex::Gpu::DeviceVector<Population> m_send_buffer;
  amrex::Gpu::DeviceVector<Population> m_recv_buffer;
  amrex::Gpu::PinnedVector<Population> m_send_host_buffer;
  amrex::Gpu::PinnedVector<Population> m_recv_host_buffer;
};

} // namespace lbm3d

#endif
