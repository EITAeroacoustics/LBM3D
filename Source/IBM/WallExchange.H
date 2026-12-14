#ifndef LBM3D_WALL_EXCHANGE_H_
#define LBM3D_WALL_EXCHANGE_H_
#include <AMReX_Math.H>
#include <EbTransportData.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>
#include <map>
#include <limits>
#include <type_traits>

namespace lbm3d::ibm {
// Sparse host-staged peer exchange shared by the response and both guards.
// Each plan uses one tag and completes all requests before reusing buffers.
class WallExchange {
public:
  template <class T> using Device = amrex::Gpu::DeviceVector<T>;
  // Public device-lambda argument type required by CUDA.
  struct Exchange {
    std::vector<int> counts, offsets, groups, peers;
    amrex::Gpu::PinnedVector<double> values;
    Device<int> indices;
    Device<double> buffer;
    std::size_t DeviceBytes() const {
      return indices.size() * sizeof(int) + buffer.size() * sizeof(double);
    }
    void Prepare(bool allocate = true) {
      std::size_t total = 0;
      for (int count : counts) {
        AMREX_ALWAYS_ASSERT(count >= 0);
        if (count)
          peers.push_back(int(offsets.size()));
        offsets.push_back(int(total));
        total += count;
        AMREX_ALWAYS_ASSERT(total <= std::numeric_limits<int>::max() / 3);
      }
      if (allocate) {
        values.resize(total);
        buffer.resize(total);
      }
    }
    void Upload() {
      AMREX_ALWAYS_ASSERT(groups.size() == values.size());
      WallExchange::Upload(groups, indices);
    }
  };

protected:
  template <class T>
  static void Upload(std::vector<T> const& host, Device<T>& device) {
    device.resize(host.size());
    if (host.size())
      amrex::Gpu::copy(amrex::Gpu::hostToDevice, host.begin(), host.end(),
                       device.begin());
  }
  static int Count(std::size_t n) {
    AMREX_ALWAYS_ASSERT(n < std::size_t(std::numeric_limits<int>::max()));
    return int(n);
  }
  // Initialization only. These record counts describe geometric dependencies,
  // not the much shorter FP64 packets used during time integration.
  static void DiscoverPeers(Exchange& send, Exchange& recv) {
    namespace mpi = amrex::ParallelDescriptor;
    AMREX_ALWAYS_ASSERT(Count(send.counts.size()) == mpi::NProcs());
    recv.counts.resize(send.counts.size());
    BL_MPI_REQUIRE(MPI_Alltoall(send.counts.data(), 1, MPI_INT,
                                recv.counts.data(), 1, MPI_INT,
                                mpi::Communicator()));
    send.Prepare(false);
    recv.Prepare(false);
  }
  template <class Record>
  static std::vector<Record> RouteRecords(Exchange const& send,
                                          Exchange const& recv,
                                          std::vector<Record> const& records) {
    static_assert(std::is_trivially_copyable_v<Record>);
    AMREX_ALWAYS_ASSERT(Count(records.size()) ==
                        send.offsets.back() + send.counts.back());
    std::vector<Record> result(recv.offsets.back() + recv.counts.back());
    MPI_Datatype type;
    BL_MPI_REQUIRE(MPI_Type_contiguous(sizeof(Record), MPI_BYTE, &type));
    BL_MPI_REQUIRE(MPI_Type_commit(&type));
    BL_MPI_REQUIRE(MPI_Alltoallv(records.data(), send.counts.data(),
                                 send.offsets.data(), type, result.data(),
                                 recv.counts.data(), recv.offsets.data(), type,
                                 amrex::ParallelDescriptor::Communicator()));
    BL_MPI_REQUIRE(MPI_Type_free(&type));
    return result;
  }
  int m_tag = amrex::ParallelDescriptor::SeqNum();
  std::vector<MPI_Request> m_pending;
  void Transfer(Exchange const& send, Exchange const& receive,
                double const* outgoing, double* incoming, int width,
                int const* lengths = nullptr,
                MPI_Status* statuses = MPI_STATUSES_IGNORE) {
    MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();
    auto& pending = m_pending;
    pending.clear();
    for (int peer : receive.peers)
      BL_MPI_REQUIRE(MPI_Irecv(incoming + width * receive.offsets[peer],
                               width * receive.counts[peer], MPI_DOUBLE, peer,
                               m_tag, comm, &pending.emplace_back()));
    for (std::size_t lane = 0; lane < send.peers.size(); ++lane) {
      int const peer = send.peers[lane];
      int const count = lengths ? lengths[lane] : width * send.counts[peer];
      BL_MPI_REQUIRE(MPI_Isend(outgoing + width * send.offsets[peer], count,
                               MPI_DOUBLE, peer, m_tag, comm,
                               &pending.emplace_back()));
    }
    if (!pending.empty())
      BL_MPI_REQUIRE(
          MPI_Waitall(Count(pending.size()), pending.data(), statuses));
  }
};
} // namespace lbm3d::ibm
#endif
