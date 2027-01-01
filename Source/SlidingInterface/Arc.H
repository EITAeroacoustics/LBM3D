#ifndef LBM3D_SLIDING_ARC_H_
#define LBM3D_SLIDING_ARC_H_

#include "Transfer.H"

namespace lbm3d::sliding {
// Top-hat sectors of equal pitch. The two angular frames can cross a sector
// edge within the step. Split the trapezoid there and integrate both linear
// pieces exactly. Units are angular cells, not radians.
struct RingPhase {
  int base;
  Real left, right;
};
AMREX_GPU_HOST_DEVICE inline RingPhase phaseShift(Real shift, Real advance) {
  Real const low = shift + (advance < 0 ? advance : 0);
  Real const width = std::abs(advance);
  int const base = int(std::floor(low));
  Real const a = low - base;
  Real const over = a + width - 1;
  Real const left =
      over > 0 ? (1 - a) * (1 - a) / (2 * width) : 1 - (a + .5 * width);
  Real const right = over > 0 ? over * over / (2 * width) : 0;
  return {base, left, right};
}
} // namespace lbm3d::sliding
#endif
