#ifndef LBM3D_ARCHIVE_COLLECTIVES_H_
#define LBM3D_ARCHIVE_COLLECTIVES_H_
#include <AMReX_ParallelDescriptor.H>
#include <mpi.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>

namespace lbm3d::case_io {
inline std::uint64_t GlobalXor(std::uint64_t word) {
  std::uint64_t result = 0;
  BL_MPI_REQUIRE(MPI_Allreduce(&word, &result, 1, MPI_UINT64_T, MPI_BXOR,
                               amrex::ParallelDescriptor::Communicator()));
  return result;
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
  BL_MPI_REQUIRE(
      MPI_Bcast(&length, 1, MPI_UINT64_T, owner, pd::Communicator()));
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
