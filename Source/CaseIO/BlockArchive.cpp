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
  if (!archive_io::Agreed(amrex::ParallelDescriptor::Communicator(), driver))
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
