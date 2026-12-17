#ifndef LBM3D_FWH_GEOMETRY_H_
#define LBM3D_FWH_GEOMETRY_H_

#include <FwhInput.H>
#include <FwhStencil.H>
#include <AMReX_Geometry.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <cstdint>
#include <functional>

namespace lbm3d::preprocess::fwh {

using Point = std::array<double, 3>;
using Id = std::int64_t;

struct Bounds {
  Point lower{}, upper{};
};

struct Vertex {
  Id id;
  Point position;
};

struct CutFacet {
  Id id;
  amrex::IntVect cell;
  int block;
  std::uint8_t patch;
  Point centroid, normal;
  double area;
  std::size_t first, count;
  int level = 0;
};

// Only final panels require interpolation storage.
struct Facet : CutFacet {
  FwhStencil stencil{};
};

struct CutTile {
  std::vector<CutFacet> facets;
  std::vector<Vertex> corners;
};

struct Surface {
  input::FwhSurface request;
  int level;
  Bounds requested, actual, shift;
  // Local incidence only. File rows are assigned separately in case I/O.
  std::vector<Vertex> vertices;
  std::vector<std::size_t> connectivity;
  std::vector<Facet> facets;
  amrex::Long global_count = 0;
  double global_area = 0.;
  int base = 0;
};

Bounds ActualBounds(input::FwhSurface const&, int, amrex::Geometry const&);
// Collective. The caller supplies the candidate flow level, its actual
// AMReX block layout and the coarsening exponent per plane
// (candidate level minus coarsest participating level, in patch ID order).
// Zero coarsening means that only the candidate level is involved.
Surface Build(input::FwhSurface const& request, int level,
              amrex::Geometry const& geometry, amrex::BoxArray const& boxes,
              amrex::DistributionMapping const& mapping,
              std::array<int, 6> const& coarsen_planes = {});
// Called in the rank-local EB2 context, including empty tiles. The tile
// list belongs to one owning AMReX block. No collective calls in the sink.
using TileSink =
    std::function<void(CutTile const&, amrex::BoxArray const&, int)>;
Surface Cut(input::FwhSurface const& request, int level,
            amrex::Geometry const& geometry, amrex::BoxArray const& boxes,
            amrex::DistributionMapping const& mapping,
            std::array<int, 6> const& coarsen_planes,
            amrex::BoxArray const* exclude, bool halo, TileSink const& sink);

} // namespace lbm3d::preprocess::fwh
#endif
