#ifndef LBM3D_EB_SAMPLE_PLAN_H_
#define LBM3D_EB_SAMPLE_PLAN_H_
#include <EbTransportData.H>
#include <SurfelData.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <string>

namespace lbm3d::preprocess {
// Collective CPU preflight, before fluid records are released. Return compact
// AA counts only on the I/O rank. Invalid source stencils fail the build.
std::string BuildEbSamplePlan(amrex::BoxArray const&,
                              amrex::DistributionMapping const&,
                              amrex::Geometry const&,
                              std::vector<SurfelBoxData> const&,
                              std::vector<case_io::EbBlock> const&);
} // namespace lbm3d::preprocess
#endif
