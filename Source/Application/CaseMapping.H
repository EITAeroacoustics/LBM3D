#ifndef LBM3D_APPLICATION_CASE_MAPPING_H_
#define LBM3D_APPLICATION_CASE_MAPPING_H_

#include <AMReX_DistributionMapping.H>

namespace lbm3d {

struct LoadedCasePackage;

// Assign package boxes to the MPI ranks of this solver run.
amrex::DistributionMapping SelectLevelMapping(LoadedCasePackage const& package,
                                              int level, bool report_details);
amrex::DistributionMapping SelectCaseMapping(LoadedCasePackage const& package,
                                             bool report_details);

} // namespace lbm3d

#endif
