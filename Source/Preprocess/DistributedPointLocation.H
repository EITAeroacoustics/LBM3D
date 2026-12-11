#ifndef LBM3D_PREPROCESS_DISTRIBUTED_POINT_LOCATION_H_
#define LBM3D_PREPROCESS_DISTRIBUTED_POINT_LOCATION_H_

#include "StlSurface.H"

#include <array>
#include <cstdint>
#include <vector>

namespace lbm3d::preprocess {

// Research-only distributed ray parity. Construction routes each STL shard's
// facets by y/z projection; Locate collectively returns classifications for
// each rank's own query points. Neither operation gathers the full STL mesh.
class DistributedSolidPointLocation {
public:
  DistributedSolidPointLocation(StlShard const& shard,
                                SurfaceBounds const& bounds);

  // A point on a facet or a projected triangle edge is ambiguous and causes a
  // collective error. Callers must provide a point strictly off the surface.
  std::vector<char> Locate(std::vector<Point3> const& local_points) const;
  std::size_t LocalFacetCopies() const { return m_facets.size(); }

private:
  struct BinnedFacet {
    std::uint64_t bin_id;
    SurfaceTriangle triangle;
  };

  std::uint64_t BinId(Point3 const& point) const;

  SurfaceBounds m_bounds;
  std::array<int, 2> m_counts{};
  std::array<double, 2> m_widths{};
  std::vector<BinnedFacet> m_facets;
};

} // namespace lbm3d::preprocess

#endif
