#ifndef LBM3D_HALO_EXCHANGE_H_
#define LBM3D_HALO_EXCHANGE_H_

#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_BoxList.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Periodicity.H>

#include "Distribution.H"

#include <vector>

namespace lbm3d::detail {

// Stream zero produces outgoing populations and performs local copies.
// Split collisions use consecutive streams, reserving one for H2D/unpack
// when available. Unsplit calls can use stream one for incoming data.
struct AAStreamLayout {
  int interior_count;
  int receive;

  static constexpr int Interior(int index) { return index + 1; }

  static constexpr AAStreamLayout Plan(int available, bool split_collision) {
    int const count = split_collision && available > 1
                          ? (available == 2 ? 1 : available - 2)
                          : 0;
    return {count, available > count + 1 ? count + 1 : 0};
  }
};

inline constexpr int halo_group_size = 128;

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

// A consecutive run of up to halo_group_size values in one exchange tag.
// The tag lookup is done once while building the exchange plan.
struct HaloExchangeGroup {
  amrex::Long first_cell = 0;
  int tag_index = 0;
  int count = 0;
};

} // namespace lbm3d::detail

namespace lbm3d {

// Exchange only the populations read across each interface. The destination
// still has one ghost cell, but each face or edge carries only its needed q.
// D3Q19 has no direction crossing three axes, so corner ghost values are
// unused. Both ranks derive face orientation and q from AMReX FillBoundary
// geometry and the fixed D3Q19 stencil; no direction or normal is sent over
// MPI.
class HaloExchange {
public:
  struct AABoxDependencies {
    // Remote producers are collided before Begin; all other valid cells are
    // collided while the exchange is in flight.
    amrex::BoxList remote_send_producers;
    amrex::BoxList after_remote_cells;
  };

  // Indexed by the local FAB position in DistributionFab::IndexArray().
  using AADependencyPlan = std::vector<AABoxDependencies>;

  // Cached Array4 views require f to remain defined for this exchanger's life.
  HaloExchange(DistributionFab& f, amrex::Periodicity const& periodicity);

  // Begin/Finish also handle local-only exchange when there are no MPI peers.
  void BeginFill();
  void BeginScatterAA();
  void Finish();
  void Finish(detail::AAStreamLayout streams);
  bool HasRemoteExchange() const;
  // Host staging mirrors both device buffers one for one.
  std::size_t BufferBytesPerMemorySpace() const {
    return (m_send_buffer.size() + m_recv_buffer.size()) * sizeof(Population);
  }
  AADependencyPlan const& Dependencies(bool even) const {
    return even ? m_even_dependencies : m_odd_dependencies;
  }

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
    bool forward_targets_disjoint = true;
    amrex::Long send_count = 0;
    amrex::Long recv_count = 0;
    std::vector<Segment> local;
    std::vector<Segment> send;
    std::vector<Segment> recv;
    std::vector<Peer> send_peers;
    std::vector<Peer> recv_peers;
    amrex::Gpu::DeviceVector<lbm3d::detail::HaloExchangeTag> local_tags;
    amrex::Gpu::DeviceVector<lbm3d::detail::HaloExchangeTag> send_tags;
    amrex::Gpu::DeviceVector<lbm3d::detail::HaloExchangeTag> recv_tags;
    amrex::Gpu::DeviceVector<lbm3d::detail::HaloExchangeGroup> local_groups;
    amrex::Gpu::DeviceVector<lbm3d::detail::HaloExchangeGroup> send_groups;
    amrex::Gpu::DeviceVector<lbm3d::detail::HaloExchangeGroup> recv_groups;
  };

  static void BuildPlan(Plan& plan, DistributionFab& f,
                        amrex::Periodicity const& periodicity);
  static bool ForwardTargetsDisjoint(Plan const& plan);
  static void CheckReverseTargets(Plan const& plan, DistributionFab const& f);

  static void PrepareTags(
      DistributionFab& f, std::vector<Segment> const& segments,
      amrex::Gpu::DeviceVector<lbm3d::detail::HaloExchangeTag>& device_tags,
      amrex::Gpu::DeviceVector<lbm3d::detail::HaloExchangeGroup>& device_groups,
      TagUsage usage);
  static void
  CopySegments(std::vector<Segment> const& segments,
               amrex::Gpu::DeviceVector<lbm3d::detail::HaloExchangeTag> const&
                   device_tags,
               amrex::Gpu::DeviceVector<lbm3d::detail::HaloExchangeGroup> const&
                   device_groups,
               Population* buffer, lbm3d::detail::HaloOperation operation,
               bool serial);

  static void AddTag(std::vector<Segment>& segments,
                     amrex::FabArrayBase::CopyComTag const& tag,
                     amrex::Box const& dst_valid, amrex::Long& count);

  static void BuildDependencies(AADependencyPlan& dependencies,
                                Plan const& plan, DistributionFab const& f,
                                bool even);

  void Begin(bool reverse);

  Plan m_plan;
  AADependencyPlan m_even_dependencies;
  AADependencyPlan m_odd_dependencies;
  amrex::Gpu::DeviceVector<Population> m_send_buffer;
  amrex::Gpu::DeviceVector<Population> m_recv_buffer;
  amrex::Gpu::PinnedVector<Population> m_send_host_buffer;
  amrex::Gpu::PinnedVector<Population> m_recv_host_buffer;
  std::vector<amrex::ParallelDescriptor::Message> m_receives;
  std::vector<amrex::ParallelDescriptor::Message> m_sends;
  bool m_active = false;
  bool m_reverse = false;
  int m_tag = 0;
};

} // namespace lbm3d

#endif
