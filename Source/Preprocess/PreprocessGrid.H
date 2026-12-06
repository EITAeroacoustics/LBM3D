#ifndef LBM3D_PREPROCESS_GRID_H_
#define LBM3D_PREPROCESS_GRID_H_

#include <AMReX_AmrMesh.H>

#include <string>
#include <vector>

namespace lbm3d {
struct RefinedLevelInput;
} // namespace lbm3d

namespace lbm3d::preprocess {

class InitialGrid : public amrex::AmrMesh {
public:
  bool IsSingleLevel() const { return max_level == 0; }
  void Build() { MakeNewGrids(0.0); }
  void UseBaseLayout(amrex::BoxArray const& boxes) {
    m_boxes = boxes;
    m_mapping = amrex::DistributionMapping(m_boxes);
  }
  amrex::BoxArray const& Boxes() const { return m_boxes; }
  amrex::DistributionMapping const& Mapping() const { return m_mapping; }

private:
  void
  MakeNewLevelFromScratch(int, amrex::Real, amrex::BoxArray const& boxes,
                          amrex::DistributionMapping const& mapping) override {
    m_boxes = boxes;
    m_mapping = mapping;
  }

  amrex::BoxArray m_boxes;
  amrex::DistributionMapping m_mapping;
};

std::vector<RefinedLevelInput>
ConfigureRefinedGrid(InitialGrid& grid, int n_levels, bool sparse_layout,
                     std::string const& layout_file);

} // namespace lbm3d::preprocess

#endif
