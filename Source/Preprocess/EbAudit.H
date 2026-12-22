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
// Only locally generated plans guarantee one-cell reach and one plan per
// owned block. Package readback may describe other routes.
enum class EbAuditRouting { AllRanks, GeneratedNeighbors };

// Collective on the actual write or read mapping, before Complete publication.
void AuditEbTransport(amrex::BoxArray const& boxes,
                      amrex::DistributionMapping const& mapping,
                      amrex::Geometry const& geometry,
                      std::span<SurfelBoxData const> fluid,
                      std::span<case_io::EbBlock const> plans,
                      EbAuditRouting routing = EbAuditRouting::AllRanks);

// Consume the one-cell peers from the same generated layout as the sample plan.
void AuditEbTransport(amrex::BoxArray const& boxes,
                      amrex::DistributionMapping const& mapping,
                      amrex::Geometry const& geometry,
                      std::span<SurfelBoxData const> fluid,
                      std::span<case_io::EbBlock const> plans,
                      std::vector<int> peers);
} // namespace lbm3d::preprocess
#endif
