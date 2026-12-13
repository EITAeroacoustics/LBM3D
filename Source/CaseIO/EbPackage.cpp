#include <algorithm>
#include "BlockArchive.H"
#include <sstream>
#include <AMReX_BLProfiler.H>
#include "EbPackage.H"
#include "CasePackagePrivate.H"
#include "EbBlockCodec.H"
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

namespace lbm3d {
std::vector<case_io::EbBlock>
ReadEbBlocks(std::string const& directory, LoadedCasePackage const& package,
             amrex::DistributionMapping const& mapping) {
  BL_PROFILE("LBM.ReadEbBlocks");
  namespace mpi = amrex::ParallelDescriptor;
  int const level = package.surfel_level;
  if (package.version != case_io::detail::case_version_v20 || level < 1 ||
      level != LevelCount(package) - 1)
    throw std::invalid_argument("EB2 block read requires a V20 finest level.");
  auto const& boxes = LevelBoxes(package, level);
  auto const geometry = LevelGeometry(package, level);
  if (mapping.size() != boxes.size())
    throw std::invalid_argument("EB2 mapping length mismatch.");
  std::vector<case_io::EbBlock> plans;
  try {
    case_io::ReadArchive(directory + "/EB2", mapping,
                         [&](int id, std::string const& data) {
                           auto& block = plans.emplace_back();
                           block.box_id = id;
                           std::istringstream stream(data);
                           case_io::detail::EbBlockCodec codec(stream);
                           codec.Transfer(block, level, package.eb_subdivisions,
                                          geometry, boxes);
                         });
  } catch (std::exception const& error) {
    throw std::runtime_error(
        std::string("V20 EB2 read failed. Regenerate the package. ") +
        error.what());
  }
  std::sort(plans.begin(), plans.end(),
            [](auto const& a, auto const& b) { return a.box_id < b.box_id; });
  return plans;
}
} // namespace lbm3d
