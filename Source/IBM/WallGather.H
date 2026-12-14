#ifndef LBM3D_WALL_GATHER_H_
#define LBM3D_WALL_GATHER_H_
#include "WallExchange.H"

namespace lbm3d::ibm {
// Route one scalar or vector per requested global cell and direction.
class WallGather : public WallExchange {
public:
  using Key = std::array<int, 4>;
  struct Gather {
    Exchange send, recv;
    Device<int> slots;
    Device<double> output;
    std::size_t DeviceBytes() const {
      return send.DeviceBytes() + recv.DeviceBytes() +
             slots.size() * sizeof(int) + output.size() * sizeof(double);
    }
  };

protected:
  // Each needed key occurs once per consumer. Negative slots refer to
  // remote data, nonnegative ones to an existing device-local value.
  static void BuildGather(Gather& plan, std::map<Key, int> const& local,
                          std::vector<std::pair<Key, int>> const& needs,
                          int width) {
    namespace mpi = amrex::ParallelDescriptor;
    int const ranks = mpi::NProcs();
    auto& send = plan.send;
    auto& recv = plan.recv;
    std::vector<std::vector<int>> peers(ranks);
    std::vector<int> slots(needs.size());
    Count(needs.size() * width);
    for (int i = 0; i < Count(needs.size()); ++i) {
      auto const& [key, rank] = needs[i];
      if (rank == mpi::MyProc())
        slots[i] = local.at(key);
      else
        peers[rank].push_back(i);
    }
    std::vector<Key> requests;
    for (auto const& indices : peers) {
      recv.counts.push_back(Count(indices.size()));
      for (int index : indices) {
        requests.push_back(needs[index].first);
        slots[index] = -Count(requests.size());
      }
    }
    send.counts.resize(ranks);
    auto comm = mpi::Communicator();
    BL_MPI_REQUIRE(MPI_Alltoall(recv.counts.data(), 1, MPI_INT,
                                send.counts.data(), 1, MPI_INT, comm));
    send.Prepare(false);
    recv.Prepare(false);
    std::vector<Key> incoming(send.offsets.back() + send.counts.back());
    static_assert(sizeof(Key) == 4 * sizeof(int));
    MPI_Datatype key_type;
    BL_MPI_REQUIRE(MPI_Type_contiguous(4, MPI_INT, &key_type));
    BL_MPI_REQUIRE(MPI_Type_commit(&key_type));
    BL_MPI_REQUIRE(MPI_Alltoallv(requests.data(), recv.counts.data(),
                                 recv.offsets.data(), key_type, incoming.data(),
                                 send.counts.data(), send.offsets.data(),
                                 key_type, comm));
    BL_MPI_REQUIRE(MPI_Type_free(&key_type));
    for (auto const& key : incoming)
      send.groups.push_back(local.at(key));
    Upload(send.groups, send.indices);
    Upload(slots, plan.slots);
    send.buffer.resize(width * incoming.size());
    send.values.resize(send.buffer.size());
    recv.buffer.resize(width * requests.size());
    recv.values.resize(recv.buffer.size());
    plan.output.resize(width * slots.size());
  }

public:
  // CUDA requires public enclosing functions for extended device lambdas.
  template <int width> void Fetch(Gather& plan, double const* source) {
    auto& send = plan.send;
    auto& recv = plan.recv;
    if (!send.indices.empty()) {
      auto const* ids = send.indices.data();
      auto* out = send.buffer.data();
      amrex::ParallelFor(Count(send.indices.size()),
                         [=] AMREX_GPU_DEVICE(int i) noexcept {
                           for (int j = 0; j < width; ++j)
                             out[width * i + j] = source[width * ids[i] + j];
                         });
      amrex::Gpu::copy(amrex::Gpu::deviceToHost, send.buffer.begin(),
                       send.buffer.end(), send.values.begin());
    }
    Transfer(send, recv, send.values.data(), recv.values.data(), width);
    // Receive-only ranks may immediately reuse pinned storage on the next call.
    if (!recv.buffer.empty())
      amrex::Gpu::copy(amrex::Gpu::hostToDevice, recv.values.begin(),
                       recv.values.end(), recv.buffer.begin());
    auto const* remote = recv.buffer.data();
    auto const* slots = plan.slots.data();
    auto* dst = plan.output.data();
    amrex::ParallelFor(
        Count(plan.slots.size()), [=] AMREX_GPU_DEVICE(int i) noexcept {
          int const id = slots[i];
          for (int j = 0; j < width; ++j)
            dst[width * i + j] = id >= 0 ? source[width * id + j]
                                         : remote[width * (-1 - id) + j];
        });
  }
};
} // namespace lbm3d::ibm
#endif
