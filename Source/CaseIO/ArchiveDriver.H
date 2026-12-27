#ifndef LBM3D_ARCHIVE_DRIVER_H_
#define LBM3D_ARCHIVE_DRIVER_H_
#include <stdexcept>
#include <string>

namespace lbm3d::case_io {
enum class Driver { Mpio };
constexpr char const* DriverName(Driver driver) {
  return driver == Driver::Mpio ? "mpio" : "unknown";
}
inline Driver ResolveDriver(std::string const& request) {
  if (request == "auto" || request == "mpio")
    return Driver::Mpio;
  throw std::invalid_argument("hdf5_driver must be auto or mpio");
}
Driver OutputDriver();
// Check local parallel HDF5 setup and propagate failures to all ranks.
void ValidateDriver(Driver driver);
} // namespace lbm3d::case_io
#endif
