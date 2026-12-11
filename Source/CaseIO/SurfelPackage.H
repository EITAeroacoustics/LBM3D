#ifndef LBM3D_SURFEL_PACKAGE_H_
#define LBM3D_SURFEL_PACKAGE_H_

#include <SurfelData.H>

#include <string>
#include <vector>

namespace amrex {
class BoxArray;
class DistributionMapping;
} // namespace amrex

namespace lbm3d {

struct LoadedCasePackage;

// Available while a refined package is being written, before Complete exists.
std::vector<SurfelFluidCellData>
ReadRefinedSurfelFluidCells(std::string const& directory, int level,
                            int box_id);
std::vector<SurfelBoxData>
ReadRefinedSurfelBoxes(std::string const& directory,
                       LoadedCasePackage const& package,
                       amrex::DistributionMapping const& finest_mapping);
std::vector<SurfelBoxData>
ReadRefinedSurfelFacetBoxes(std::string const& directory,
                            LoadedCasePackage const& package,
                            amrex::DistributionMapping const& finest_mapping);
std::vector<SurfelBoxData>
ReadRefinedFluidBoxes(std::string const& directory,
                      LoadedCasePackage const& package, int level,
                      amrex::DistributionMapping const& mapping);

// Each rank reads only the files for its owned valid boxes. A box file exists
// even when that box has no surfels, so a new mapping can read it.
std::vector<SurfelBoxData>
ReadSurfelBoxes(std::string const& directory, amrex::BoxArray const& boxes,
                amrex::DistributionMapping const& mapping);
// Optional visualization geometry, read only when the final surface output is
// requested. Existing simulation data do not need these polygon vertices.
std::vector<SurfelBoxData>
ReadSurfelFacetBoxes(std::string const& directory, amrex::BoxArray const& boxes,
                     amrex::DistributionMapping const& mapping);
// Read the fluid prefix of one box without allocating its direction records.
std::vector<SurfelFluidCellData>
ReadSurfelFluidCells(std::string const& directory, int box_id);

} // namespace lbm3d

#endif
