#ifndef LBM3D_CASE_DATA_H_
#define LBM3D_CASE_DATA_H_

#include <AMReX_REAL.H>

#include <PhysicalConditions.H>

namespace lbm3d {

struct MacroscopicState {
  amrex::Real rho;
  amrex::Real ux;
  amrex::Real uy;
  amrex::Real uz;
};

} // namespace lbm3d

#endif
