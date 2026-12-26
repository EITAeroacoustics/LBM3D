#ifndef LBM3D_ARCHIVE_COLLECTIVES_H_
#define LBM3D_ARCHIVE_COLLECTIVES_H_
#include <AMReX_ParallelDescriptor.H>
#ifdef AMREX_USE_GPU
#include <mpi.h>
#endif
#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>

namespace lbm3d::case_io {
inline std::uint64_t GlobalXor(std::uint64_t word) {
#ifdef AMREX_USE_GPU
  // Preserve the solver's checkpoint and surface-output collective.
  std::uint64_t result = 0;
  BL_MPI_REQUIRE(MPI_Allreduce(&word, &result, 1, MPI_UINT64_T, MPI_BXOR,
                               amrex::ParallelDescriptor::Communicator()));
  return result;
#else
  // Each rank contributes at most one per bit, so every sum fits in int
  // even at INT_MAX ranks. Its parity gives the XOR bit on every rank.
  constexpr int bits = std::numeric_limits<std::uint64_t>::digits;
  int counts[bits];
  for (int bit = 0; bit < bits; ++bit)
    counts[bit] = static_cast<int>((word >> bit) & 1u);
  amrex::ParallelDescriptor::ReduceIntSum(counts, bits);
  std::uint64_t result = 0;
  for (int bit = 0; bit < bits; ++bit)
    result |= static_cast<std::uint64_t>(counts[bit] & 1) << bit;
  return result;
#endif
}
// Keep the reduction separate so archive timing excludes message transfer.
inline int FirstFailure(bool failed) {
  namespace pd = amrex::ParallelDescriptor;
  int rank = failed ? pd::MyProc() : pd::NProcs();
  pd::ReduceIntMin(rank);
  return rank;
}
inline std::string FailureMessage(int owner, std::string const& local) {
  namespace pd = amrex::ParallelDescriptor;
  std::uint64_t length = local.size();
  pd::Bcast(&length, 1, owner);
  std::string text = pd::MyProc() == owner ? local : std::string(length, ' ');
  for (std::size_t first = 0; first < text.size();) {
    int n = static_cast<int>(std::min<std::size_t>(
        text.size() - first, std::numeric_limits<int>::max()));
    pd::Bcast(text.data() + first, n, owner);
    first += n;
  }
  return text;
}
} // namespace lbm3d::case_io
#endif
