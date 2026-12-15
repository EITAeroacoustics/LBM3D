#ifndef LBM3D_DRIVER_H_
#define LBM3D_DRIVER_H_

#include "SingleLevelDriver.H"

namespace lbm3d {

// Source compatibility for existing applications linked against LBM3D::solver.
using Driver = SingleLevelDriver;

} // namespace lbm3d

#endif
