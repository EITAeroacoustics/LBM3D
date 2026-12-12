#ifndef LBM3D_RUN_SINGLE_PACKAGE_H_
#define LBM3D_RUN_SINGLE_PACKAGE_H_

#include <InputSession.H>
#include <string>

namespace lbm3d {

struct LoadedCasePackage;

input::RunResult RunSinglePackage(std::string const& directory,
                                  LoadedCasePackage const& package,
                                  bool mapping_detail,
                                  bool protect_probe_files);

} // namespace lbm3d

#endif
