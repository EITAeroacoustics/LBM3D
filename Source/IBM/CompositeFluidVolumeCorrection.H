#ifndef LBM3D_COMPOSITE_FLUID_VOLUME_CORRECTION_H_
#define LBM3D_COMPOSITE_FLUID_VOLUME_CORRECTION_H_

#include <Distribution.H>
#include <PhysicalPopulations.H>
#include <SurfelPackage.H>

#include <AMReX_REAL.H>

#include <memory>
#include <vector>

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
  double MissingFluidMass(std::vector<PhysicalPopulationReader> const& readers);

private:
  struct Level {
    std::unique_ptr<SurfelGpuSampler> sampler;
    std::vector<double> missing_volumes;
  };

  std::vector<Level> m_levels;
  double m_missing_volume = 0.0;
};

} // namespace lbm3d::ibm

#endif
