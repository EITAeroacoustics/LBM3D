#ifndef LBM3D_SURFACE_SUPPORT_ARCHIVE_H_
#define LBM3D_SURFACE_SUPPORT_ARCHIVE_H_
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <string>
#include <SurfaceStencil.H>
#include <SurfelData.H>
#include <AMReX_Geometry.H>

namespace lbm3d::case_io {
// The local order matches facets, including blocks with no polygons.
void WriteSurfaceSupport(std::string const& directory, int level,
                         amrex::Geometry const&, amrex::BoxArray const&,
                         amrex::DistributionMapping const&,
                         std::vector<SurfelBoxData> const&,
                         std::vector<SurfaceStencil> const&);
std::vector<SurfaceStencil>
ReadSurfaceSupport(std::string const& directory, int level,
                   amrex::Geometry const&, amrex::BoxArray const&,
                   amrex::DistributionMapping const&,
                   std::vector<SurfelBoxData> const&);
} // namespace lbm3d::case_io
#endif
