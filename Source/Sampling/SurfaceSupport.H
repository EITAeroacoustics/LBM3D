#ifndef LBM3D_SURFACE_SUPPORT_H_
#define LBM3D_SURFACE_SUPPORT_H_
#include <GridQuery.H>
#include <map>
#include <SurfaceStencil.H>
#include <SurfelData.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <string>

namespace lbm3d {
class OutputMask;
enum class SupportSearch { Standard, VisibleThreeCellRetry };
// Local preflight for ordered FW-H geometry. Coordinate failures across
// ranks before describing the surface. A valid facet returns nullptr.
char const* FacetGeometryError(SurfelFacetData const&) noexcept;
std::array<double, 3> FacetCentroid(SurfelFacetData const&,
                                    double* area = nullptr);
namespace support {
struct SupportLayout {
  std::vector<int> needed;
  // Keep intersections only for local boxes needing a new stencil.
  std::map<int, grid::Hits> patches;
};
SupportLayout NeededBoxes(amrex::BoxArray const&,
                          std::vector<SurfelBoxData> const&, bool build_tables);
void CheckRanks(std::string const&);
std::string Location(std::string const&, SurfelBoxData const&,
                     SurfelFacetData const&);
std::vector<SurfaceStencil>
Build(amrex::Geometry const&, amrex::BoxArray const&,
      amrex::DistributionMapping const&, OutputMask const&, int level,
      std::vector<SurfelBoxData> const&, std::string const& label,
      std::vector<SurfelBoxData> const* all_bodies, SupportSearch,
      SupportLayout const& layout, std::string& error);

// Optional for native output. Insufficient support must not prevent a run
// which never requests that diagnostic.
bool Precompute(amrex::Geometry const&, amrex::BoxArray const&,
                amrex::DistributionMapping const&, int level,
                std::vector<SurfelBoxData> const&,
                std::vector<SurfaceStencil>&);
} // namespace support
} // namespace lbm3d
#endif
