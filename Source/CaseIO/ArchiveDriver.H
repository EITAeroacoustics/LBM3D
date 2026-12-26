#ifndef LBM3D_ARCHIVE_DRIVER_H_
#define LBM3D_ARCHIVE_DRIVER_H_
#include <stdexcept>
#include <string>

namespace lbm3d::case_io {
enum class Driver { Mpio, Subfiling };
constexpr char const* DriverName(Driver driver) {
  return driver == Driver::Mpio ? "mpio" : "subfiling";
}
inline Driver ResolveDriver(std::string const& request) {
  if (request == "auto" || request == "mpio")
    return Driver::Mpio;
  if (request == "subfiling")
    return Driver::Subfiling;
  throw std::invalid_argument("hdf5_driver must be auto, mpio or subfiling");
}
// Output policy is independent of the driver recorded in an input archive.
Driver OutputDriver();
void ValidateDriver(Driver driver);
} // namespace lbm3d::case_io
#endif
