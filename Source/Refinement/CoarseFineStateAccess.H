#ifndef LBM3D_COARSE_FINE_STATE_ACCESS_H_
#define LBM3D_COARSE_FINE_STATE_ACCESS_H_

#include <LBM3D.H>

namespace lbm3d::detail {

// Internal bridge for the fixed 2:1 interface. This header is not installed.
class CoarseFineStateAccess {
public:
  struct Stencil {
    amrex::Real const* weights;
    int const* cx;
    int const* cy;
    int const* cz;
    amrex::GpuArray<int, d3q19::ndir> opposite;
  };

  static DistributionFab& State(LBM3D& solver) { return solver.m_distribution; }
  static DistributionFab const& State(LBM3D const& solver) {
    return solver.m_distribution;
  }
  static bool IsInitialized(LBM3D const& solver) {
    return solver.m_initialized;
  }
  static bool HasBodyForce(LBM3D const& solver) {
    return solver.m_has_body_force;
  }
  static Stencil StencilData(LBM3D const& solver) {
    return {solver.m_weights_device.data(), solver.m_cx_device.data(),
            solver.m_cy_device.data(), solver.m_cz_device.data(),
            solver.m_opposite};
  }
  static bool HasExtrapolation(LBM3D const& solver) {
    for (int face = 0; face < 6; ++face)
      if (IsExtrapolated(solver.m_boundary.Face(face)))
        return true;
    return false;
  }
  static void RefreshHaloAfterEvenStep(LBM3D& solver) {
    solver.FillHaloAfterEvenStep();
  }
};

} // namespace lbm3d::detail

#endif
