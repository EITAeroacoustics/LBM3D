#ifndef LBM3D_TESTS_IBM_REFLECTED_TARGET_REFERENCE_H_
#define LBM3D_TESTS_IBM_REFLECTED_TARGET_REFERENCE_H_

#include <ReflectedTargetPlan.H>
#include <SurfelPlan.H>

namespace lbm3d::preprocess {

// CPU geometry reference for the static reflected transport tests.
std::vector<ReflectedSourcePlan>
BuildReflectedTargetPlan(std::vector<SurfelRecord> const& surfels,
                         std::vector<DirectionalSurfel> const& directions,
                         Point3 const& domain_lower, Point3 const& cell_size,
                         FluidCellMoment const& fluid_moment,
                         ValidGridCell const& valid_cell);

} // namespace lbm3d::preprocess

#endif
