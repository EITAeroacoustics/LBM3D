#include "EbPackage.H"
#include "BlockArchive.H"
#include "CasePackagePrivate.H"
#include "EbBlockCodec.H"
#include <AMReX_BLProfiler.H>

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace lbm3d {

void ReadEbWork(std::string const& directory, LoadedCasePackage const& package,
                std::function<void(int, EbBlockWork)> const& consume) {
  if (!package.has_surfels || package.surfel_level < 1)
    throw std::invalid_argument(
        "EB2 work estimates require a refined Surfel package.");
  auto const& boxes = LevelBoxes(package, package.surfel_level);
  auto const path = directory + "/EbWork";
  std::ifstream input(path);
  if (!input)
    throw std::runtime_error("Cannot open " + path +
                             ". Check access or regenerate the package.");
  for (int b = 0; b < boxes.size(); ++b) {
    int id;
    EbBlockWork row;
    if (!(input >> id >> row.sources >> row.arrivals) || id != b ||
        row.sources < 0 || row.arrivals < 0)
      throw std::runtime_error("Invalid EB2 work counts for box " +
                               std::to_string(b) + " in " + path +
                               ". Regenerate the package.");
    consume(b, row);
  }
  input >> std::ws;
  if (input.bad())
    throw std::runtime_error("I/O error reading " + path + ".");
  if (!input.eof())
    throw std::runtime_error("Unexpected records in " + path +
                             ". Regenerate the package.");
}

std::vector<case_io::EbBlock>
ReadEbBlocks(std::string const& directory, LoadedCasePackage const& package,
             amrex::DistributionMapping const& mapping) {
  BL_PROFILE("LBM.ReadEbBlocks");
  namespace mpi = amrex::ParallelDescriptor;
  int const level = package.surfel_level;
  if (!package.has_surfels ||
      package.version != case_io::detail::case_version_v23 || level < 1 ||
      level != LevelCount(package) - 1)
    throw std::invalid_argument(
        "EB2 block read requires a V23 EB2 finest level.");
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
        std::string("V23 EB2 read failed. Regenerate the package. ") +
        error.what());
  }
  std::sort(plans.begin(), plans.end(),
            [](auto const& a, auto const& b) { return a.box_id < b.box_id; });
  return plans;
}
} // namespace lbm3d
