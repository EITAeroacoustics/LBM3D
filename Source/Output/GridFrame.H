#ifndef LBM3D_GRID_FRAME_H_
#define LBM3D_GRID_FRAME_H_

#include <PhysicalPopulations.H>
#include <AMReX_Geometry.H>

namespace lbm3d {

// Sampling only. The state and its reader refer to the same completed
// AA step. Finish all device reads before returning to the integrator.
// File encoders may borrow sampled rows and geometry, never this reader.
struct GridLevel {
  amrex::Geometry const& geometry;
  DistributionFab const& state;
  PhysicalPopulationReader reader;
  int step;
  double time;
};

} // namespace lbm3d
#endif
