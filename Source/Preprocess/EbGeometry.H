#ifndef LBM3D_EB_GEOMETRY_H_
#define LBM3D_EB_GEOMETRY_H_

#include "EbSurface.H"
#include <EbTransportData.H>
#include <SurfelData.H>
#include <AMReX_LayoutData.H>
#include <functional>

namespace lbm3d::preprocess {

// Inspect each local finest block, including inactive ones. The references
// are valid only for the duration of the synchronous callback.
void VisitFinestEbBlocks(
    EbSurface const& surface, amrex::AmrMesh const& mesh,
    std::function<void(SurfelBoxData const&, case_io::EbBlock const&)> const&
        visit);

// Only the finest level defines transport plans. Their local slots
// follow the geometry layout, including boxes outside the active region.
struct EbLevelData {
  amrex::LayoutData<SurfelBoxData> fluid;
  amrex::LayoutData<case_io::EbBlock> plans;

  EbLevelData(amrex::BoxArray const& boxes,
              amrex::DistributionMapping const& mapping)
      : fluid(boxes, mapping) {}
  EbLevelData(EbLevelData&&) = default;
  EbLevelData& operator=(EbLevelData&&) = default;
};

EbLevelData BuildEbGeometry(EbSurface const& surface, int levels_to_finest,
                            amrex::BoxArray const& boxes,
                            amrex::DistributionMapping const& mapping,
                            amrex::Geometry const& geometry,
                            amrex::BoxArray const* covered);

} // namespace lbm3d::preprocess
#endif
