#ifndef LBM3D_STATE_STREAM_H_
#define LBM3D_STATE_STREAM_H_

namespace lbm3d {
class LBM3D;

// Test-only valid-cell AA storage stream, in global box order.
void StreamStateToFifo(LBM3D const& solver);

} // namespace lbm3d

#endif
