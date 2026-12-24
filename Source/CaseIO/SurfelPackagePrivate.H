#ifndef LBM3D_SURFEL_PACKAGE_PRIVATE_H_
#define LBM3D_SURFEL_PACKAGE_PRIVATE_H_

#include <string>
#include <vector>

namespace amrex {
class BoxArray;
}

namespace lbm3d {
struct LoadedCasePackage;
struct SurfelBoxData;

namespace case_io {
class RecordLayout;
struct EbBlock;

// Internal readers share a partition without exposing it in the SDK.
std::vector<SurfelBoxData> ReadRefinedSurfelFacetBoxes(std::string const&,
                                                       LoadedCasePackage const&,
                                                       RecordLayout const&);
std::vector<SurfelBoxData> ReadRefinedFluidBoxes(std::string const&,
                                                 LoadedCasePackage const&, int,
                                                 RecordLayout const&);
std::vector<EbBlock> ReadEbBlocks(std::string const&, LoadedCasePackage const&,
                                  RecordLayout const&);

enum class SurfelRecords { Fluid, Facets };
std::vector<SurfelBoxData> ReadSurfelRecords(std::string const&,
                                             amrex::BoxArray const&,
                                             RecordLayout const&,
                                             SurfelRecords);
} // namespace case_io
} // namespace lbm3d

namespace lbm3d::surfel_package_detail {

inline constexpr char const* eb_fluid_version = "LBM3D_EB2_FLUID_V24";
inline constexpr char const* facet_version = "LBM3D_EB2_FACETS_V1";

} // namespace lbm3d::surfel_package_detail

#endif
