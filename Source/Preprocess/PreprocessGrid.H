#ifndef LBM3D_PREPROCESS_GRID_H_
#define LBM3D_PREPROCESS_GRID_H_

#include <RefinedLevelInput.H>

#include <AMReX_AmrMesh.H>

#include <span>
#include <string>
#include <vector>

namespace lbm3d::preprocess {

class InitialGrid final : public amrex::AmrMesh {
public:
  using amrex::AmrMesh::AmrMesh;
  static InitialGrid Build(int levels, int eb_subdivisions,
                           std::string const& layout_file);
  bool RetainBlocks(int level, std::span<unsigned char const> keep,
                    amrex::Long removed);
  std::vector<RefinedLevelInput> FineLevels() const;

private:
  void ErrorEst(int level, amrex::TagBoxArray& tags, amrex::Real, int) override;
  void GenerateTagged(std::vector<amrex::BoxArray> regions);
  void Install(int level, amrex::BoxArray const& boxes);

  // Input tags exist only while MakeNewGrids runs.
  std::vector<amrex::BoxArray> m_regions;
};

std::vector<amrex::BoxArray> ReadRegions(amrex::Box domain, int levels,
                                         bool require_rectangle,
                                         amrex::IntVect const& max_size);
void WriteLayout(std::string const& path, amrex::AmrMesh const& mesh);
} // namespace lbm3d::preprocess

#endif
