#include "EbPackage.H"
#include "BlockArchive.H"
#include "CasePackagePrivate.H"
#include "EbBlockCodec.H"
#include "SurfelPackagePrivate.H"
#include <AMReX_BLProfiler.H>

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace lbm3d {

std::vector<EbRoutePair> ReadEbRoutes(std::string const& directory, int boxes) {
  auto const path = directory + "/EbRoutes";
  std::ifstream input(path), id(directory + "/EB2/Identity");
  std::string identity, line;
  auto invalid = [&] {
    return std::runtime_error("Invalid " + path +
                              ". Regenerate the case package.");
  };
  if (!std::getline(id, identity) ||
      !identity.starts_with("LBM3D_HDF5_2 Records ") ||
      !std::getline(input, line) || line != "AA1 " + identity)
    throw invalid();
  auto hash = case_io::Digest(identity.data(), identity.size());
  std::vector<EbRoutePair> pairs;
  std::pair<int, int> previous{-1, -1};
  while (std::getline(input, line)) {
    if (line == "end " + std::to_string(hash)) {
      if (input.peek() != EOF || input.bad())
        throw invalid();
      return pairs;
    }
    std::istringstream row(line);
    EbRoutePair edge;
    if (!(row >> edge.a >> edge.b >> edge.even >> edge.odd) || !row.eof() ||
        edge.a < 0 || edge.a >= edge.b || edge.b >= boxes || edge.even < 0 ||
        edge.odd < 0 || !(edge.even || edge.odd) ||
        std::pair{edge.a, edge.b} <= previous)
      throw invalid();
    previous = {edge.a, edge.b};
    pairs.push_back(edge);
    hash = case_io::Digest(line.data(), line.size(), hash);
  }
  throw invalid();
}

std::vector<EbSampleGroup> ReadEbSamples(std::string const& directory,
                                         int level, int boxes) {
  auto const path = directory + "/EbSamples";
  auto invalid = [&] {
    return std::runtime_error("Invalid " + path +
                              ". Regenerate the case package.");
  };
  std::ifstream input(path), eb(directory + "/EB2/Identity"),
      fluid(directory + "/Level" + std::to_string(level) + "/Surfels/Identity");
  std::string line, a, b;
  if (!std::getline(eb, a) || !std::getline(fluid, b) ||
      !a.starts_with("LBM3D_HDF5_2 Records ") ||
      !b.starts_with("LBM3D_HDF5_2 Records ") || !std::getline(input, line) ||
      line != "AA1 " + a + " " + b)
    throw invalid();
  auto hash = case_io::Digest("", 0);
  std::vector<EbSampleGroup> groups;
  while (std::getline(input, line)) {
    if (line.starts_with("end ")) {
      if (line != "end " + std::to_string(hash) || input.peek() != EOF ||
          input.bad())
        throw invalid();
      return groups;
    }
    std::istringstream row(line);
    EbSampleGroup group;
    if (!(row >> group.even >> group.odd) || group.even < 0 || group.odd < 0 ||
        !(group.even || group.odd))
      throw invalid();
    while (!row.eof()) {
      int id;
      if (!(row >> id) || id < 0 || id >= boxes ||
          (!group.ids.empty() && id <= group.ids.back()))
        throw invalid();
      group.ids.push_back(id);
    }
    if (group.ids.size() < 2 ||
        (!groups.empty() && groups.back().ids >= group.ids))
      throw invalid();
    groups.push_back(std::move(group));
    line += '\n';
    hash = case_io::Digest(line.data(), line.size(), hash);
  }
  throw invalid();
}

void ReadEbWork(std::string const& directory, LoadedCasePackage const& package,
                std::function<void(int, EbBlockWork)> const& consume) {
  (void)package.FilesFor(directory);
  if (!case_io::detail::SupportedCase(package.version) ||
      !package.has_surfels || package.surfel_level < 1)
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
  return case_io::ReadEbBlocks(directory, package, mapping);
}

std::vector<case_io::EbBlock>
case_io::ReadEbBlocks(std::string const& directory,
                      LoadedCasePackage const& package,
                      RecordLayout const& layout) {
  BL_PROFILE("LBM.ReadEbBlocks");
  int const level = package.surfel_level;
  if (!package.has_surfels ||
      !case_io::detail::SupportedCase(package.version) || level < 1 ||
      level != LevelCount(package) - 1)
    throw std::invalid_argument(
        "EB2 block read requires a V25 EB2 finest level.");
  auto const& boxes = LevelBoxes(package, level);
  auto const geometry = LevelGeometry(package, level);
  if (layout.mapping.size() != boxes.size())
    throw std::invalid_argument("EB2 mapping length mismatch.");
  std::vector<case_io::EbBlock> plans;
  try {
    case_io::ReadRecordViews(
        directory + "/EB2", layout,
        [&](int id, std::string_view data) {
          BL_PROFILE("LBM.DecodeEbBlock");
          if (plans.empty())
            plans.reserve(layout.Ids().size());
          auto& block = plans.emplace_back();
          block.box_id = id;
          case_io::detail::EbBlockCodec codec(data);
          codec.Transfer(block, level, package.eb_subdivisions, geometry,
                         boxes);
        },
        case_io::RecordBatch::Standard);
  } catch (std::exception const& error) {
    throw std::runtime_error(
        std::string("V25 EB2 read failed. Regenerate the package. ") +
        error.what());
  }
  std::sort(plans.begin(), plans.end(),
            [](auto const& a, auto const& b) { return a.box_id < b.box_id; });
  return plans;
}
} // namespace lbm3d
