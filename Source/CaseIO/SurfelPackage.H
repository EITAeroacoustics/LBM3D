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

// Collective V23 reads. Every rank participates, including empty owners.
std::vector<SurfelBoxData>
ReadRefinedSurfelFacetBoxes(std::string const& directory,
                            LoadedCasePackage const& package,
                            amrex::DistributionMapping const& finest_mapping);
std::vector<SurfelBoxData>
ReadRefinedFluidBoxes(std::string const& directory,
                      LoadedCasePackage const& package, int level,
                      amrex::DistributionMapping const& mapping);

// The mapping determines which indexed records each rank reads.
std::vector<SurfelBoxData>
ReadSurfelBoxes(std::string const& directory, amrex::BoxArray const& boxes,
                amrex::DistributionMapping const& mapping);
// Optional visualization geometry, read only when the final surface output is
// requested. Existing simulation data do not need these polygon vertices.
std::vector<SurfelBoxData>
ReadSurfelFacetBoxes(std::string const& directory, amrex::BoxArray const& boxes,
                     amrex::DistributionMapping const& mapping);

} // namespace lbm3d

#endif
