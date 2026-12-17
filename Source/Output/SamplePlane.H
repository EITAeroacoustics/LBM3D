#ifndef LBM3D_SAMPLE_PLANE_H_
#define LBM3D_SAMPLE_PLANE_H_

#include <string>
#include <vector>

namespace amrex {
class BoxArray;
} // namespace amrex

namespace lbm3d {
class LBM3D;
class OutputMask;

// Output visible cells at their native refinement level.
void WriteNativePlane(std::vector<LBM3D const*> const& levels,
                      std::vector<amrex::BoxArray> const& covered, int axis,
                      int index, std::string const& path,
                      OutputMask* mask = nullptr, int first_step = -1);

} // namespace lbm3d

#endif
