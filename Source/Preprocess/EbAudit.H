#ifndef LBM3D_EB_AUDIT_H_
#define LBM3D_EB_AUDIT_H_

#include <EbTransportData.H>
#include <SurfelData.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <span>
#include <vector>

namespace lbm3d::preprocess {
// Collective on the actual write or read mapping. Only generated plans
// guarantee one-cell reach. Package readback uses all ranks (empty list).
void AuditEbTransport(amrex::BoxArray const& boxes,
                      amrex::DistributionMapping const& mapping,
                      amrex::Geometry const& geometry,
                      std::span<SurfelBoxData const> fluid,
                      std::span<case_io::EbBlock const> plans,
                      std::vector<int> peers = {});
} // namespace lbm3d::preprocess
#endif
