#ifndef LBM3D_COMPOSITE_METRICS_H_
#define LBM3D_COMPOSITE_METRICS_H_

#include <AMReX_BoxArray.H>
#include <AMReX_REAL.H>

#include "PhysicalStateDiagnostics.H"

#include <array>
#include <memory>
#include <vector>

namespace lbm3d {

class LBM3D;
class FixedHierarchyDriver;

struct CompositeMoments {
  amrex::Real mass = 0.0;
  std::array<amrex::Real, 3> momentum{};
  amrex::Real kinetic_energy = 0.0;
  // Unweighted extrema on the same uncovered lattice cells as the integrals.
  amrex::Real min_rho = 0.0;
  amrex::Real min_f = 0.0;
  amrex::Real max_ma = 0.0;
  MachPeak peak{};

  bool Valid() const { return min_rho > 0.0 && min_f > 0.0; }
};

// Cache child coverage for repeated, collective diagnostics. The solvers and
// their layouts must outlive this object; completed AA steps may advance them.
class CompositeStateSampler {
public:
  // Use the hierarchy's own level order and child footprints.
  explicit CompositeStateSampler(FixedHierarchyDriver const& hierarchy);
  // For independently constructed levels, the caller supplies footprints.
  CompositeStateSampler(std::vector<LBM3D const*> levels,
                        std::vector<amrex::BoxArray> const& covered_regions);
  ~CompositeStateSampler();

  CompositeMoments Moments() const;
  PhysicalStateCheck CheckState() const;

private:
  struct Impl;
  std::unique_ptr<Impl> m_impl;
};

// Cell-volume integrals over cells outside each child footprint. Immersed
// solid/cut cells remain whole-cell lattice contributions; callers separately
// apply their fluid-volume correction. Momentum and kinetic energy use the
// physical velocity, including the half-step body-force correction. Each
// BoxArray is the child footprint in its parent level's index space.
CompositeMoments
ComputeCompositeMoments(std::vector<LBM3D const*> const& levels,
                        std::vector<amrex::BoxArray> const& covered_regions);

} // namespace lbm3d

#endif
