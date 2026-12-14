#ifndef LBM3D_EB_WALL_GUARD_H_
#define LBM3D_EB_WALL_GUARD_H_
#include "ReflectedTransportData.H"

namespace lbm3d::case_io {
// A facet is a fine EB2 cell within one transport cell of the source.
// For n<=8 its local index is in [-8,15]^3. Zero denotes no second side.
// A negative record ends an ordered chain. Incident q alternates at each hit.
inline int WallFacetCode(CellIndex const& offset) {
  return 1 + (offset[0] + 8) + 24 * ((offset[1] + 8) + 24 * (offset[2] + 8));
}
inline CellIndex WallFacetOffset(int code) {
  --code;
  return {code % 24 - 8, (code / 24) % 24 - 8, code / 576 - 8};
}
inline CellIndex WallFacetCell(CellIndex const& source, int subdivisions,
                               int code) {
  auto key = WallFacetOffset(code);
  for (int d = 0; d < 3; ++d)
    key[d] += source[d] * subdivisions;
  return key;
}
// Reverse path from the receiving cell. q is the reverse start direction.
// Negative code indicates an odd contact index (opposite incident q).
struct WallDeposit {
  int q, code;
  double volume, angular_norm;
  // Volume-weighted departure displacement relative to the fluid centroid.
  // Reversing the path makes this the arrival moment for outgoing -q.
  Point3 offset{};
};
struct WallSpinLink {
  CellIndex receiver;
  double volume, norm;
  // A unit spin about axis i transfers column i of the force couple.
  std::array<Point3, 3> transfer{};
};
// Earlier/later encode the incident direction by the same sign rule as
// WallDeposit. Each distinct ordered pair sums both contact shares.
struct WallReturnPair {
  int q, earlier, later;
  double volume;
};
struct WallSpin {
  CellIndex center;
  std::vector<WallDeposit> deposits;
  std::vector<WallSpinLink> links;
  std::vector<WallReturnPair> returns;
};
struct WallGroupMember {
  CellIndex facet, root;
};
struct EbWallGuard {
  int q = 0;
  Point3 low{},
      high{}; // physical offsets relative to the source fluid centroid
  std::vector<int> contacts;
  static constexpr int radix = 24 * 24 * 24 + 1;
};
} // namespace lbm3d::case_io
#endif
