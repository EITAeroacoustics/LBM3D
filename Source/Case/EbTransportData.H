#ifndef LBM3D_EB_TRANSPORT_DATA_H_
#define LBM3D_EB_TRANSPORT_DATA_H_

#include <D3Q19.H>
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

struct EbBlock {
  int box_id = -1;
  std::vector<EbBoundary> boundaries;
  // A direction without routes uses ordinary direct streaming.
  std::vector<EbTransportCell> sources;
  std::vector<GradientStencilData> gradients;
};

} // namespace lbm3d::case_io
#endif
