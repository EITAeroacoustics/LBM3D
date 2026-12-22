#ifndef LBM3D_IBM_MPI_OFFSETS_H_
#define LBM3D_IBM_MPI_OFFSETS_H_

#include <AMReX_BLassert.H>
#include <AMReX_ParallelDescriptor.H>
#include <mpi.h>

#include <cstddef>
#include <limits>
#include <type_traits>
#include <vector>

namespace lbm3d::ibm::detail {

// Callers build nondecreasing prefix offsets. MPI_Alltoallv uses int counts
// and displacements, so the scaled total must also fit in int.
inline void CheckMpiOffsets(std::vector<int> const& offsets, int stride) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      stride > 0 && offsets.back() <= std::numeric_limits<int>::max() / stride,
      "IBM MPI exchange exceeds the int count or displacement range.");
}

// Initialization uses global AMReX rank order, including empty peers. Keep
// offsets in records so one-to-one replies can reverse them at a new width.
inline std::vector<int> ReceiveOffsets(std::vector<int> const& send,
                                       int max_width, char const* error) {
  namespace pd = amrex::ParallelDescriptor;
  int const ranks = pd::NProcs();
  AMREX_ALWAYS_ASSERT(send.size() == std::size_t(ranks) + 1 && max_width > 0);
  std::vector<int> counts(ranks);
  for (int r = 0; r < ranks; ++r)
    counts[r] = send[r + 1] - send[r];
  std::vector<int> offsets(send.size());
  BL_MPI_REQUIRE(MPI_Alltoall(counts.data(), 1, MPI_INT, offsets.data() + 1, 1,
                              MPI_INT, pd::Communicator()));
  int const limit = std::numeric_limits<int>::max() / max_width;
  for (int r = 0; r < ranks; ++r) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        offsets[r + 1] >= 0 && offsets[r + 1] <= limit - offsets[r], error);
    offsets[r + 1] += offsets[r];
  }
  return offsets;
}

struct MpiLayout {
  std::vector<int> counts, positions;
  MpiLayout(std::vector<int> const& offsets, int stride)
      : counts(offsets.size() - 1), positions(counts.size()) {
    CheckMpiOffsets(offsets, stride);
    for (std::size_t r = 0; r < counts.size(); ++r) {
      positions[r] = stride * offsets[r];
      counts[r] = stride * (offsets[r + 1] - offsets[r]);
    }
  }
};

// Direction masks use packed MPI_INT fields. Route, row and volume records
// retain their original MPI_BYTE layout. Check both spans before allocation.
template <int fields = 1, class T>
std::vector<T> ExchangePayload(std::vector<T> const& values,
                               std::vector<int> const& outgoing,
                               std::vector<int> const& incoming) {
  static_assert(std::is_trivially_copyable_v<T>);
  constexpr bool integers = std::is_same_v<T, int>;
  static_assert(fields > 0 && (integers || fields == 1));
  AMREX_ALWAYS_ASSERT(
      outgoing.size() == incoming.size() &&
      outgoing.size() == std::size_t(amrex::ParallelDescriptor::NProcs()) + 1 &&
      values.size() == std::size_t(outgoing.back()) * fields);
  constexpr int stride = integers ? fields : int(sizeof(T));
  auto const datatype = integers ? MPI_INT : MPI_BYTE;
  MpiLayout const send(outgoing, stride), receive(incoming, stride);
  std::vector<T> result(std::size_t(incoming.back()) * fields);
  BL_MPI_REQUIRE(MPI_Alltoallv(
      values.data(), send.counts.data(), send.positions.data(), datatype,
      result.data(), receive.counts.data(), receive.positions.data(), datatype,
      amrex::ParallelDescriptor::Communicator()));
  return result;
}

} // namespace lbm3d::ibm::detail

#endif
