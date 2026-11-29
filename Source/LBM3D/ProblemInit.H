#ifndef LBM3D_PROBLEM_INIT_H_
#define LBM3D_PROBLEM_INIT_H_

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

#include <functional>

// Host entry point supplied by each example. Initialize rho and three
// velocities on valid cells; the macro state has no ghost cells.
// The callback stays on the host; each example launches its own GPU kernel.
namespace lbm3d {

using ProblemInit = std::function<void(amrex::MultiFab&,
                                       amrex::Geometry const&)>;

} // namespace lbm3d

#endif
