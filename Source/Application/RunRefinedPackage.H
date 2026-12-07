#ifndef LBM3D_RUN_REFINED_PACKAGE_H_
#define LBM3D_RUN_REFINED_PACKAGE_H_

#include <string>

namespace lbm3d {

struct LoadedCasePackage;

void RunRefinedPackage(std::string const& directory,
                       LoadedCasePackage const& package, bool mapping_detail);

} // namespace lbm3d

#endif
