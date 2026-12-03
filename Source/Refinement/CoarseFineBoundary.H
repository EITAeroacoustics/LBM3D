#ifndef LBM3D_COARSE_FINE_BOUNDARY_H_
#define LBM3D_COARSE_FINE_BOUNDARY_H_

#include <LBM3D.H>

#include <AMReX_BoxList.H>

#include <vector>

namespace lbm3d {

// Fixed 2:1 coarse-to-fine incoming distributions. The fine patch is a
// rectangular region strictly inside the coarse domain. Coarse snapshots
// use the fine boxes coarsened by two, with only two ghost cells; no full
// coarse-field copy is kept.
class CoarseFineBoundary {
public:
  CoarseFineBoundary(LBM3D& coarse, LBM3D& fine,
                     amrex::Box const& coarse_region);

  void SaveCoarseOld();
  void SaveCoarseNew();
  // Call after fine even AA step, before its odd step reads the ghost.
  void FillFineHalfStep();
  // Call after fine odd AA step to supply the missing incoming populations.
  void FillFineFullStep();
  // Synchronize covered coarse physical populations from eight fine cells.
  void RestrictFineToCoarse();

private:
  LBM3D& m_coarse;
  LBM3D& m_fine;
  amrex::Box m_fine_region;
  DistributionFab m_coarse_old;
  DistributionFab m_coarse_new;
  std::vector<amrex::BoxList> m_ghost_regions;
  std::vector<amrex::BoxList> m_border_regions;
  std::optional<PhysicalPopulationReader> m_old_reader;
  std::optional<PhysicalPopulationReader> m_new_reader;
};

} // namespace lbm3d

#endif
