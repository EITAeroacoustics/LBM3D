#ifndef LBM3D_HALO_EXCHANGE_H_
#define LBM3D_HALO_EXCHANGE_H_

#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Periodicity.H>

#include <functional>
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
  // MPI buffers contain only Real populations.
  amrex::Array4<amrex::Real> src;
  amrex::Array4<amrex::Real> dst;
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
  HaloExchange(amrex::MultiFab& f,
               amrex::Periodicity const& periodicity);

  [[nodiscard]] bool hasMultipleIncomingPeers(bool reverse) const noexcept {
    return reverse ? m_send_peers.size() > 1 : m_recv_peers.size() > 1;
  }
  void Fill(std::function<void()> const& before_wait = {});
  void ScatterAA(std::function<void()> const& before_wait = {});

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

  static void PrepareTags(
      amrex::MultiFab& f, std::vector<Segment> const& segments,
      amrex::Gpu::DeviceVector<lbm3d::detail::HaloExchangeTag>& device_tags,
      TagUsage usage);
  static void CopySegments(
      std::vector<Segment> const& segments,
      amrex::Gpu::DeviceVector<lbm3d::detail::HaloExchangeTag> const& device_tags,
      amrex::Real* buffer, lbm3d::detail::HaloOperation operation,
      bool serial);

  void AddTag(std::vector<Segment>& segments,
              amrex::FabArrayBase::CopyComTag const& tag,
              amrex::Box const& dst_valid, amrex::Long& count);

  void Exchange(bool reverse, std::function<void()> const& before_wait);

  bool m_serial_local = false;
  bool m_serial_recv = false;
  bool m_reverse_local_separate = false;
  std::vector<Segment> m_local;
  std::vector<Segment> m_reverse_local;
  std::vector<Segment> m_send;
  std::vector<Segment> m_recv;
  std::vector<Peer> m_send_peers;
  std::vector<Peer> m_recv_peers;
  amrex::Gpu::DeviceVector<lbm3d::detail::HaloExchangeTag> m_local_tags;
  amrex::Gpu::DeviceVector<lbm3d::detail::HaloExchangeTag> m_reverse_local_tags;
  amrex::Gpu::DeviceVector<lbm3d::detail::HaloExchangeTag> m_send_tags;
  amrex::Gpu::DeviceVector<lbm3d::detail::HaloExchangeTag> m_recv_tags;
  amrex::Gpu::DeviceVector<amrex::Real> m_send_buffer;
  amrex::Gpu::DeviceVector<amrex::Real> m_recv_buffer;
  amrex::Gpu::PinnedVector<amrex::Real> m_send_host_buffer;
  amrex::Gpu::PinnedVector<amrex::Real> m_recv_host_buffer;
};

} // namespace lbm3d

#endif
