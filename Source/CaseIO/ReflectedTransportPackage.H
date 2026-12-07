#ifndef LBM3D_REFLECTED_TRANSPORT_PACKAGE_H_
#define LBM3D_REFLECTED_TRANSPORT_PACKAGE_H_

#include <ReflectedTransportData.H>

#include <string>

namespace lbm3d::case_io {

// Any solver rank can read its owned boxes after the package is remapped.
ReflectedTransportBoxData
ReadReflectedTransportBox(std::string const& directory, int level, int box_id);

} // namespace lbm3d::case_io

#endif
