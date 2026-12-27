#include "BlockArchive.H"
#include "Mpio.H"
#include <AMReX_ParmParse.H>
#include <AMReX_ParallelDescriptor.H>

namespace lbm3d::case_io {
Driver OutputDriver() {
  std::string request = "auto";
  amrex::ParmParse("io").query("hdf5_driver", request);
  return ResolveDriver(request);
}
void ValidateDriver(Driver driver) {
  // Probe SELF so a local property-list failure cannot strand peers in HDF5.
  auto access = H5Pcreate(H5P_FILE_ACCESS);
  bool ok = driver == Driver::Mpio && access >= 0 &&
            archive_io::Configure(access, MPI_COMM_SELF);
  if (access >= 0)
    ok &= H5Pclose(access) >= 0;
  int failed = !ok;
  amrex::ParallelDescriptor::ReduceIntMax(failed);
  if (failed)
    throw std::runtime_error(
        "Invalid driver or cannot configure parallel HDF5 MPIO");
}
std::uint64_t Digest(char const* data, std::size_t size, std::uint64_t seed) {
  for (std::size_t i = 0; i < size; ++i)
    seed = (seed ^ static_cast<unsigned char>(data[i])) * 1099511628211ULL;
  return seed;
}
} // namespace lbm3d::case_io
