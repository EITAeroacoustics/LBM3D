#ifndef LBM3D_REFLECTED_TRANSPORT_PACKAGE_H_
#define LBM3D_REFLECTED_TRANSPORT_PACKAGE_H_

#include <ReflectedTransportData.H>

#include <string>
#include <vector>

namespace amrex {
class DistributionMapping;
}

namespace lbm3d {

struct LoadedCasePackage;

std::vector<case_io::ReflectedTransportBoxData>
ReadRefinedTransportBoxes(std::string const& directory,
                          LoadedCasePackage const& package,
                          amrex::DistributionMapping const& finest_mapping);

} // namespace lbm3d

namespace lbm3d::case_io {

// Any solver rank can read its owned boxes after the package is remapped.
ReflectedTransportBoxData
ReadReflectedTransportBox(std::string const& directory, int level, int box_id);

} // namespace lbm3d::case_io

#endif
