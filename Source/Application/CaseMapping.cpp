#include <AMReX_BLProfiler.H>
#include "CaseMapping.H"

#include <CasePackage.H>

#include <AMReX.H>
#include <AMReX_GpuDevice.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <mpi.h>
#include <AMReX_ParmParse.H>
#include <AMReX_BoxList.H>
#include <cmath>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

namespace lbm3d {
namespace {

constexpr int mapping_report_bytes = 512;

std::string CurrentRankSignature() {
  char host[MPI_MAX_PROCESSOR_NAME];
  int length = 0;
  BL_MPI_REQUIRE(MPI_Get_processor_name(host, &length));
  std::ostringstream text;
  text << std::string(host, length) << '|' << amrex::Gpu::Device::deviceName()
       << '|' << amrex::Gpu::Device::devicePropMajor() << '.'
       << amrex::Gpu::Device::devicePropMinor() << '|'
       << amrex::Gpu::Device::totalGlobalMem() << '|';
  char const* visible = std::getenv("CUDA_VISIBLE_DEVICES");
  text << (visible == nullptr ? "unset" : visible) << '|'
       << amrex::Gpu::Device::deviceId();
  return text.str();
}

void ReportMapping(LoadedCasePackage const& package, int level,
                   amrex::DistributionMapping const& mapping) {
  char const* visible = std::getenv("CUDA_VISIBLE_DEVICES");
  int const device_id = amrex::Gpu::Device::deviceId();
  std::ostringstream metadata;
  metadata << "device_id=" << device_id
           << " visible_devices=" << (visible == nullptr ? "unset" : visible);
  std::string const local_metadata = metadata.str();
  std::string const local_signature = CurrentRankSignature();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      local_metadata.size() + local_signature.size() + 2 <=
          mapping_report_bytes,
      "Rank mapping report exceeds its metadata field size.");
  std::array<char, mapping_report_bytes> local_bytes{};
  std::copy(local_metadata.begin(), local_metadata.end(), local_bytes.begin());
  std::copy(local_signature.begin(), local_signature.end(),
            local_bytes.begin() + local_metadata.size() + 1);
  int const ranks = amrex::ParallelDescriptor::NProcs();
  std::vector<char> gathered;
  if (amrex::ParallelDescriptor::IOProcessor()) {
    gathered.resize(static_cast<std::size_t>(ranks) * mapping_report_bytes);
  }
  amrex::ParallelDescriptor::Gather(
      local_bytes.data(), mapping_report_bytes, gathered.data(),
      mapping_report_bytes, amrex::ParallelDescriptor::IOProcessorNumber());
  if (!amrex::ParallelDescriptor::IOProcessor()) {
    return;
  }
  auto const& boxes = LevelBoxes(package, level);
  std::vector<int> box_counts(ranks);
  std::vector<amrex::Long> cell_counts(ranks);
  std::vector<std::string> box_ids(ranks);
  auto const& owners = mapping.ProcessorMap();
  for (int box = 0; box < boxes.size(); ++box) {
    int const rank = owners[box];
    if (box_counts[rank]++ != 0) {
      box_ids[rank] += ',';
    }
    box_ids[rank] += std::to_string(box);
    cell_counts[rank] += boxes[box].numPts();
  }
  std::string const level_label =
      level == 0 ? "" : "level=" + std::to_string(level) + " ";
  for (int rank = 0; rank < ranks; ++rank) {
    char const* row =
        gathered.data() + static_cast<std::size_t>(rank) * mapping_report_bytes;
    std::string const rank_metadata(row);
    std::string const rank_signature(row + rank_metadata.size() + 1);
    amrex::Print() << "CASE_MAPPING " << level_label << "rank=" << rank << ' '
                   << rank_metadata << " boxes=" << box_counts[rank]
                   << " cells=" << cell_counts[rank]
                   << " box_ids=" << box_ids[rank]
                   << " hardware=" << rank_signature << '\n';
  }
}

amrex::Vector<double> Costs(LoadedCasePackage const& package, int level) {
  auto const& boxes = LevelBoxes(package, level);
  amrex::Vector<double> weights{1., 1., 1., 1.};
  amrex::ParmParse("lbm3d").queryarr("mapping_weights", weights);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      weights.size() == 4 &&
          std::all_of(weights.begin(), weights.end(),
                      [](double x) { return std::isfinite(x) && x >= 0; }),
      "mapping_weights requires four finite nonnegative costs for interface, "
      "sponge, sources, arrivals.");
  amrex::Vector<double> cost(boxes.size());
  amrex::BoxArray covered;
  if (level + 1 < LevelCount(package))
    covered = amrex::coarsen(LevelBoxes(package, level + 1), 2);
  for (int b = 0; b < boxes.size(); ++b) {
    auto const box = boxes[b];
    amrex::Long interface_cells = 0;
    // Number of exposed cell faces at either side of a refinement interface.
    for (int d = 0; d < 3; ++d)
      for (int sign : {-1, 1}) {
        auto shifted = amrex::shift(box, d, sign);
        if (level > 0) {
          interface_cells += box.numPts();
          for (auto const& hit : boxes.intersections(shifted))
            interface_cells -= hit.second.numPts();
        }
        for (auto const& hit : covered.intersections(shifted)) {
          auto strip = amrex::shift(hit.second, d, -sign);
          interface_cells += strip.numPts();
          for (auto const& overlap : covered.intersections(strip))
            interface_cells -= overlap.second.numPts();
        }
      }
    cost[b] = box.numPts() + weights[0] * interface_cells;
  }
  if (level == 0) {
    auto const& sponge = package.sponge_layout;
    for (int i = 0; i < sponge.boxes.size(); ++i)
      cost[sponge.ParentIndex(i)] += weights[1] * sponge.boxes[i].numPts();
  }
  if (package.has_surfels && level == package.surfel_level) {
    std::string path;
    amrex::ParmParse("package").get("path", path);
    amrex::Vector<char> buffer;
    amrex::ParallelDescriptor::ReadAndBcastFile(path + "/EbWork", buffer);
    std::istringstream input(std::string(buffer.data(), buffer.size() - 1));
    for (int b = 0; b < boxes.size(); ++b) {
      int id;
      amrex::Long sources, arrivals;
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE((input >> id >> sources >> arrivals) &&
                                           id == b && sources >= 0 &&
                                           arrivals >= 0,
                                       "Invalid EB2 work counts.");
      cost[b] += weights[2] * sources + weights[3] * arrivals;
    }
  }
  for (double value : cost)
    AMREX_ALWAYS_ASSERT(std::isfinite(value) && value > 0);
  return cost;
}
} // namespace

amrex::DistributionMapping SelectLevelMapping(LoadedCasePackage const& package,
                                              int level, bool report_details) {
  BL_PROFILE("LBM.SelectLevelMapping");
  auto const& boxes = LevelBoxes(package, level);
  std::string mode = "automatic";
  amrex::ParmParse("lbm3d").query("mapping", mode);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(mode == "automatic" ||
                                       mode == "weighted_sfc" ||
                                       mode == "weighted_knapsack",
                                   "Invalid lbm3d.mapping.");
  amrex::Print() << "CASE PACKAGE "
                 << (level == 0 ? "mapping="
                                : "level" + std::to_string(level) + "_mapping=")
                 << mode << "\n";
  amrex::DistributionMapping mapping;
  if (mode == "automatic") {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !amrex::ParmParse("lbm3d").contains("mapping_weights"),
        "mapping_weights requires a weighted mapping.");
    mapping = amrex::DistributionMapping(boxes);
  } else {
    auto cost = Costs(package, level);
    if (mode == "weighted_sfc") {
      // Keep weighted SFC cuts, but avoid independently permuting rank
      // assignments on adjacent levels. Their interfaces exchange every step.
      bool const sort_by_load = LevelCount(package) == 1;
      mapping = amrex::DistributionMapping::makeSFC(cost, boxes, sort_by_load);
    } else {
      mapping = amrex::DistributionMapping::makeKnapSack(cost);
    }
  }
  if (report_details) {
    ReportMapping(package, level, mapping);
  }
  return mapping;
}

amrex::DistributionMapping SelectCaseMapping(LoadedCasePackage const& package,
                                             bool report_details) {
  return SelectLevelMapping(package, 0, report_details);
}

} // namespace lbm3d
