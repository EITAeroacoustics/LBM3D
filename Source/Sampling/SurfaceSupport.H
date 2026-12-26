#ifndef LBM3D_SURFACE_SUPPORT_H_
#define LBM3D_SURFACE_SUPPORT_H_
#include <span>
#include <GridQuery.H>
#include <map>
#include <optional>
#include <array>
#include <cstdint>
#include <vector>
#include <SurfaceStencil.H>
#include <SurfelData.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_LayoutData.H>
#include <string>

namespace lbm3d {
class OutputMask;
enum class SupportSearch { Standard, VisibleThreeCellRetry };
// Local preflight for ordered FW-H geometry. Coordinate failures across
// ranks before describing the surface. A valid facet returns nullptr.
struct FacetProjection {
  std::array<double, 3> center;
  double area;
};
char const* FacetGeometryError(SurfelFacetData const&,
                               FacetProjection* projection = nullptr) noexcept;
std::array<double, 3> FacetCentroid(SurfelFacetData const&,
                                    double* area = nullptr);
namespace support {
struct SupportLayout {
  std::vector<int> needed;
  // Borrowed during Build only, in input box and facet order.
  std::vector<FacetProjection> const* projections = nullptr;
  // Keep intersections only for local boxes needing a new stencil.
  std::map<int, grid::Hits> patches;
};
SupportLayout NeededBoxes(amrex::BoxArray const&,
                          std::vector<SurfelBoxData> const&, bool build_tables);
void CheckRanks(std::string const&);
std::string Location(std::string const&, int box_id, std::uint64_t subcell,
                     std::array<int, 3> const& cell);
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
                std::span<SurfelBoxData const>, std::vector<SurfaceStencil>&);

// Borrow the unchanged EB layout through the synchronous archive write.
// Own one table per IndexArray slot, including blocks with no polygons.
struct NativeSupport {
  using Facets = amrex::LayoutData<SurfelBoxData>;
  explicit NativeSupport(Facets const& layout) : facets(layout) {}
  NativeSupport(Facets const&&) = delete;
  NativeSupport(NativeSupport&&) = default;

  Facets const& facets;
  std::vector<SurfaceStencil> tables;
};

std::optional<NativeSupport> Precompute(amrex::Geometry const&, int level,
                                        NativeSupport::Facets const&);
std::optional<NativeSupport> Precompute(amrex::Geometry const&, int,
                                        NativeSupport::Facets const&&) = delete;
} // namespace support
} // namespace lbm3d
#endif
