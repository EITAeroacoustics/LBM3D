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

// Write one physical macro plane on rank zero for case-level diagnostics.
// Staging uses at most 65,536 points per row batch, or one wider row.
void WriteSamplePlane(LBM3D const& solver, int axis, int cell_index,
                      std::string const& path);

void WriteNativePlane(std::vector<LBM3D const*> const& levels,
                      std::vector<amrex::BoxArray> const& covered, int axis,
                      int index, std::string const& path,
                      OutputMask* mask = nullptr, int first_step = -1);

// Write a composite, cell-centered plane on the finest level's uniform grid.
// Coarse active cells are replicated onto the fine grid; covered parent cells
// are omitted. cell_index belongs to the finest level's full domain.
void WriteSamplePlane(std::vector<LBM3D const*> const& levels,
                      std::vector<amrex::BoxArray> const& covered_regions,
                      int axis, int cell_index, std::string const& path);

} // namespace lbm3d

#endif
