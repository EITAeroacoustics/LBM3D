#ifndef LBM3D_EB_GEOMETRY_H_
#define LBM3D_EB_GEOMETRY_H_

#include "EbSurface.H"
#include <EbTransportData.H>
#include <SurfelData.H>

namespace lbm3d::preprocess {

std::vector<SurfelBoxData>
BuildEbGeometry(EbSurface const& surface, int levels_to_finest,
                amrex::BoxArray const& boxes,
                amrex::DistributionMapping const& mapping,
                amrex::Geometry const& geometry, amrex::BoxArray const* covered,
                std::vector<case_io::EbBlock>& plans, bool wall_guard = false);

} // namespace lbm3d::preprocess
#endif
