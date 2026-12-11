#include "CaseMapping.H"

#include <CasePackage.H>

#include <AMReX.H>
#include <AMReX_GpuDevice.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <mpi.h>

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

} // namespace

amrex::DistributionMapping SelectLevelMapping(LoadedCasePackage const& package,
                                              int level, bool report_details) {
  auto const& boxes = LevelBoxes(package, level);
  amrex::Print() << "CASE PACKAGE "
                 << (level == 0 ? "mapping="
                                : "level" + std::to_string(level) + "_mapping=")
                 << "automatic\n";
  amrex::DistributionMapping mapping(boxes);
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
