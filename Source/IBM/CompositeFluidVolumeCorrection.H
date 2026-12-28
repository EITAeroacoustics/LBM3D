#ifndef LBM3D_COMPOSITE_FLUID_VOLUME_CORRECTION_H_
#define LBM3D_COMPOSITE_FLUID_VOLUME_CORRECTION_H_

#include <Distribution.H>
#include <SurfelData.H>

#include <AMReX_REAL.H>

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

namespace lbm3d {
class PhysicalPopulationReader;
}

namespace lbm3d::ibm {

class SurfelGpuSampler;

// Sparse volume correction for the effective cells of a refined immersed
// body. Full-fluid cells are implicit; each stored record removes its solid
// fraction from one active level's lattice mass and volume.
class CompositeFluidVolumeCorrection {
public:
  CompositeFluidVolumeCorrection(
      std::vector<std::vector<SurfelBoxData>> local_boxes_by_level,
      std::vector<DistributionFab const*> distributions,
      std::vector<amrex::Real> cell_volumes);
  ~CompositeFluidVolumeCorrection();

  double MissingFluidVolume() const { return m_missing_volume; }
  // Local device bytes of the fixed cell plans, excluding sample workspaces.
  std::size_t CellPlanBytes(bool retained) const;
  double MissingFluidMass(std::vector<PhysicalPopulationReader> const& readers);
  // Integrated lattice momentum removed with the solid fraction of each
  // active cell; units match ComputeCompositeMoments().momentum.
  std::array<double, 3>
  MissingFluidMomentum(std::vector<PhysicalPopulationReader> const& readers);

private:
  std::vector<std::unique_ptr<SurfelGpuSampler>> m_levels;
  double m_missing_volume = 0.0;
};

} // namespace lbm3d::ibm

#endif
