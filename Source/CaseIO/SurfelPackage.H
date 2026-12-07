#ifndef LBM3D_SURFEL_PACKAGE_H_
#define LBM3D_SURFEL_PACKAGE_H_

#include <SurfelData.H>

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>

#include <string>
#include <vector>

namespace lbm3d {

// Each rank writes or reads only the files for its owned valid boxes. A box
// file exists even when that box has no surfels, so a new mapping can read it.
void WriteSurfelBoxes(std::string const& directory,
                      amrex::BoxArray const& boxes,
                      amrex::DistributionMapping const& mapping,
                      std::vector<SurfelBoxData> const& local_boxes,
                      unsigned write_threads = 1);
std::vector<SurfelBoxData>
ReadSurfelBoxes(std::string const& directory, amrex::BoxArray const& boxes,
                amrex::DistributionMapping const& mapping);
// Read the fluid prefix of one box without allocating its direction records.
std::vector<SurfelFluidCellData>
ReadSurfelFluidCells(std::string const& directory, int box_id);

} // namespace lbm3d

#endif
