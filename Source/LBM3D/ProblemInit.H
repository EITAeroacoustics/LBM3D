#ifndef LBM3D_PROBLEM_INIT_H_
#define LBM3D_PROBLEM_INIT_H_

#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

#include <functional>

// Host entry point supplied by each example. Initialize the 19 physical
// distributions on valid cells; the callback launches its own GPU kernel.
namespace lbm3d {

using ProblemInit = std::function<void(amrex::MultiFab&,
                                       amrex::Geometry const&)>;

} // namespace lbm3d

#endif
