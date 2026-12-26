#include "BlockArchive.H"
#include "Subfiling.H"
#include <AMReX_ParmParse.H>
#include <AMReX_ParallelDescriptor.H>

namespace lbm3d::case_io {
Driver OutputDriver() {
  std::string request = "auto";
  amrex::ParmParse("io").query("hdf5_driver", request);
  return ResolveDriver(request);
}
void ValidateDriver(Driver driver) {
#ifndef AMREX_USE_GPU
  // Probe only SELF before agreeing on the application communicator.
  auto access = H5Pcreate(H5P_FILE_ACCESS);
  bool ok = access >= 0 && archive_io::Configure(access, MPI_COMM_SELF, driver);
  if (access >= 0)
    ok &= H5Pclose(access) >= 0;
  int flags[]{int(!ok), int(driver == Driver::Mpio),
              int(driver == Driver::Subfiling)};
  amrex::ParallelDescriptor::ReduceIntMax(flags, 3);
  if (flags[0] && !flags[2])
    throw std::runtime_error("Cannot configure parallel HDF5 MPIO");
  if (flags[0] || (flags[1] && flags[2]))
#else
  if (!archive_io::Agreed(amrex::ParallelDescriptor::Communicator(), driver))
#endif
    throw std::runtime_error(
        "Inconsistent HDF5 driver or unavailable Subfiling (requires Subfiling "
        "VFD and MPI_THREAD_MULTIPLE)");
}
std::uint64_t Digest(char const* data, std::size_t size, std::uint64_t seed) {
  for (std::size_t i = 0; i < size; ++i)
    seed = (seed ^ static_cast<unsigned char>(data[i])) * 1099511628211ULL;
  return seed;
}
} // namespace lbm3d::case_io
