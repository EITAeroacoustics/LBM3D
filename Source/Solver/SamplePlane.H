#ifndef LBM3D_SAMPLE_PLANE_H_
#define LBM3D_SAMPLE_PLANE_H_

#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>

#include <string>
#include <vector>

namespace lbm3d {
class LBM3D;

// Write one physical macro plane on rank zero for case-level diagnostics.
void WriteSamplePlane(LBM3D const& solver, int axis, int cell_index,
                      std::string const& path);

// Write a composite, cell-centered plane on the finest level's uniform grid.
// Coarse active cells are replicated onto the fine grid; covered parent cells
// are omitted. cell_index belongs to the finest level's full domain.
void WriteSamplePlane(std::vector<LBM3D const*> const& levels,
                      std::vector<amrex::Box> const& covered_regions, int axis,
                      int cell_index, std::string const& path);
void WriteSamplePlane(std::vector<LBM3D const*> const& levels,
                      std::vector<amrex::BoxArray> const& covered_regions,
                      int axis, int cell_index, std::string const& path);

} // namespace lbm3d

#endif
