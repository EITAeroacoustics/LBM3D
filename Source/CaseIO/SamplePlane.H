#ifndef LBM3D_SAMPLE_PLANE_H_
#define LBM3D_SAMPLE_PLANE_H_

#include <string>

namespace lbm3d {
class LBM3D;

// Write one physical macro plane on rank zero for case-level diagnostics.
void WriteSamplePlane(LBM3D const& solver, int axis, int cell_index,
                      std::string const& path);

} // namespace lbm3d

#endif
