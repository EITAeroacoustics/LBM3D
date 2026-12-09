#ifndef LBM3D_PACKAGE_INITIAL_STATE_H_
#define LBM3D_PACKAGE_INITIAL_STATE_H_

#include <CaseDefinition.H>

#include <string>

namespace lbm3d {

struct GridLayout;
struct LoadedCasePackage;
struct LegacySpongeStrengths;

// Adapt one case-package level to the core's initialization callback.
CaseDefinition MakePackageCaseDefinition(
    LoadedCasePackage const& package, std::string const& directory, int level,
    GridLayout const& layout, LegacySpongeStrengths const& legacy_strengths);

} // namespace lbm3d

#endif
