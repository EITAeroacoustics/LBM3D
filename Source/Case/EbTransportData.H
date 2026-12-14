#ifndef LBM3D_EB_TRANSPORT_DATA_H_
#define LBM3D_EB_TRANSPORT_DATA_H_

#include <D3Q19.H>
#include "EbWallGuard.H"
#include <ReflectedTransportData.H>

namespace lbm3d::case_io {

// One step on a fixed wall. Each end uses its own cell's lower corner.
// Keep even returns distinct from a straight flight, even when q is unchanged.
struct EbRoute {
  case_io::CellIndex target{};
  int outgoing_direction = 0;
  int reflections = 0;
  case_io::TransportMoment departure;
  case_io::TransportMoment arrival;
  // First discrete wall encounter relative to the source lower corner.
  // Empty on straight paths. May lie outside the source cell.
  case_io::TransportMoment first_contact;
};

struct EbDirection {
  std::vector<EbRoute> routes;
  // Only odd returns transfer net momentum to a stationary body.
  case_io::TransportMoment impulse_support;
  std::array<double, 6> impulse_second{}; // xx, xy, xz, yy, yz, zz
};

struct EbTransportCell {
  case_io::CellIndex source{};
  case_io::TransportMoment fluid;
  std::array<EbDirection, d3q19::ndir> directions;
  std::vector<EbWallGuard> guards;
};

// Face order is x-low, x-high, y-low, y-high, z-low, z-high.
// Apertures are fractions. Positions are relative to the cell lower corner
// in physical units. The unit normal points into the solid.
struct EbBoundary {
  CellIndex cell{};
  double area = 0;
  Point3 centroid{}, normal{};
  std::array<double, 6> aperture{};
  std::array<std::array<double, 2>, 6> face_centroid{};
};

// Lattice units of the finest transport level, global EB2 facet index.
struct WallStencil {
  struct Entry {
    CellIndex cell;
    double weight;
  };
  CellIndex facet;
  Point3 normal;
  double area, distance, tangent_shift;
  std::vector<Entry> support;
};

// Stored once in the block containing the smallest facet (group root).
// The inverse acts on stacked 3-D tangent residuals in sorted facet order.
// No matrix is needed for independent facets.
struct WallResponse {
  struct Column {
    int q;
    Point3 projection;
  };
  struct Member {
    CellIndex facet;
    std::vector<Column> columns;
  };
  static constexpr int max_members = 64;
  std::vector<Member> members;
  std::vector<double> inverse;
};

struct EbBlock {
  std::vector<WallResponse> responses;
  bool wall_sampling = false;
  std::vector<WallStencil> stencils;
  int box_id = -1;
  bool wall_guard = false;
  std::vector<WallGroupMember> wall_groups;
  std::vector<WallSpin> spin;
  std::vector<EbBoundary> boundaries;
  // A direction without routes uses ordinary direct streaming.
  std::vector<EbTransportCell> sources;
  std::vector<GradientStencilData> gradients;
};

} // namespace lbm3d::case_io
#endif
