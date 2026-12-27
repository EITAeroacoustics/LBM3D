#include "BlockArchive.H"
#include <AMReX_ParmParse.H>

namespace lbm3d::case_io {
Driver OutputDriver() {
  std::string request = "auto";
  amrex::ParmParse("io").query("hdf5_driver", request);
  return ResolveDriver(request);
}
std::uint64_t Digest(char const* data, std::size_t size, std::uint64_t seed) {
  for (std::size_t i = 0; i < size; ++i)
    seed = (seed ^ static_cast<unsigned char>(data[i])) * 1099511628211ULL;
  return seed;
}
} // namespace lbm3d::case_io
