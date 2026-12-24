#include <algorithm>
#include "BlockArchive.H"
#include "MemoryInputBuffer.H"
#include <sstream>
#include "SurfelPackage.H"
#include "SurfelPackagePrivate.H"

#include <AMReX_BLProfiler.H>
#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_ParallelDescriptor.H>

#include <cmath>
#include <cstddef>
#include <fstream>
#include <string>
#include <string_view>
#include <utility>

namespace lbm3d {
namespace {

struct BoxCounts {
  std::size_t fluid = 0;
  std::size_t directions = 0;
};

BoxCounts ReadHeader(std::istream& input, int expected_box,
                     std::string const& path) {
  std::string version;
  int box_id = -1;
  BoxCounts counts;
  input >> version >> box_id >> counts.fluid >> counts.directions;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      static_cast<bool>(input) &&
          version == surfel_package_detail::eb_fluid_version &&
          counts.directions == 0 && box_id == expected_box,
      "Surfel box file has an invalid header: " + path);
  return counts;
}

std::vector<SurfelFluidCellData> ReadFluidCells(std::istream& input,
                                                std::size_t count,
                                                std::string const& path) {
  std::vector<SurfelFluidCellData> cells;
  for (std::size_t index = 0; index < count; ++index) {
    SurfelFluidCellData fluid;
    for (int& cell : fluid.cell) {
      input >> cell;
    }
    input >> fluid.volume;
    for (double& coordinate : fluid.centroid) {
      input >> coordinate;
    }
    bool valid = static_cast<bool>(input) && std::isfinite(fluid.volume) &&
                 fluid.volume >= 0.0;
    for (double coordinate : fluid.centroid) {
      valid = valid && std::isfinite(coordinate);
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        valid, "Surfel fluid-cell record " + std::to_string(index) +
                   " is incomplete or invalid: " + path);
    cells.push_back(fluid);
  }
  return cells;
}

SurfelBoxData ReadBox(std::string const& path, int expected_box,
                      std::string_view data) {
  case_io::MemoryInputBuffer buffer(data);
  std::istream input(&buffer);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(input.good(),
                                   "Could not read Surfel box file: " + path +
                                       "; check the case package contents.");
  BoxCounts const counts = ReadHeader(input, expected_box, path);
  SurfelBoxData box{
      expected_box, ReadFluidCells(input, counts.fluid, path), {}};
  std::string extra;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !(input >> extra), "Surfel box file has extra records: " + path);
  return box;
}

SurfelBoxData ReadFacetBox(std::string const& path, int expected_box,
                           std::string_view data) {
  case_io::MemoryInputBuffer buffer(data);
  std::istream input(&buffer);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      input.good(), "Could not read Surfel facet geometry: " + path +
                        "; regenerate the case package with the current "
                        "preprocessor before requesting surface density.");
  std::string version;
  int box_id = -1;
  std::size_t facet_count = 0;
  input >> version >> box_id >> facet_count;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      static_cast<bool>(input) &&
          version == surfel_package_detail::facet_version &&
          box_id == expected_box,
      "Invalid Surfel facet geometry header: " + path);
  SurfelBoxData box{expected_box, {}, {}};
  box.facets.reserve(facet_count);
  for (std::size_t index = 0; index < facet_count; ++index) {
    SurfelFacetData facet;
    std::size_t vertex_count = 0;
    input >> facet.subcell_id;
    for (int& coordinate : facet.surfel_cell) {
      input >> coordinate;
    }
    for (double& coordinate : facet.normal) {
      input >> coordinate;
    }
    input >> vertex_count;
    bool valid =
        static_cast<bool>(input) && vertex_count >= 3 && vertex_count <= 12;
    for (double coordinate : facet.normal) {
      valid = valid && std::isfinite(coordinate);
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(valid, "Invalid Surfel facet record " +
                                                std::to_string(index) + ": " +
                                                path);
    facet.vertices.resize(vertex_count);
    for (auto& vertex : facet.vertices) {
      for (double& coordinate : vertex) {
        input >> coordinate;
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            static_cast<bool>(input) && std::isfinite(coordinate),
            "Invalid Surfel facet vertex in " + path);
      }
    }
    box.facets.push_back(std::move(facet));
  }
  std::string extra;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !(input >> extra), "Surfel facet file has extra records: " + path);
  return box;
}

} // namespace

std::vector<SurfelBoxData>
case_io::ReadSurfelRecords(std::string const& directory,
                           amrex::BoxArray const& boxes,
                           RecordLayout const& layout, SurfelRecords records) {
  AMREX_ALWAYS_ASSERT(boxes.size() == layout.mapping.size());
  bool const fluid = records == SurfelRecords::Fluid;
  auto const path = directory + (fluid ? "/Surfels" : "/SurfelFacets");
  auto const decode = fluid ? ReadBox : ReadFacetBox;
  std::vector<SurfelBoxData> local_boxes;
  case_io::ReadRecordViews(
      path, layout,
      [&](int id, std::string_view data) {
        BL_PROFILE("LBM.DecodeSurfelBox");
        // Keep allocation failures inside the collective read handler.
        if (local_boxes.empty())
          local_boxes.reserve(layout.Ids().size());
        local_boxes.push_back(decode(path, id, data));
      },
      case_io::RecordBatch::Standard);
  std::sort(local_boxes.begin(), local_boxes.end(),
            [](auto const& a, auto const& b) { return a.box_id < b.box_id; });
  return local_boxes;
}

std::vector<SurfelBoxData>
ReadSurfelBoxes(std::string const& directory, amrex::BoxArray const& boxes,
                amrex::DistributionMapping const& mapping) {
  return case_io::ReadSurfelRecords(directory, boxes, mapping,
                                    case_io::SurfelRecords::Fluid);
}

std::vector<SurfelBoxData>
ReadSurfelFacetBoxes(std::string const& directory, amrex::BoxArray const& boxes,
                     amrex::DistributionMapping const& mapping) {
  return case_io::ReadSurfelRecords(directory, boxes, mapping,
                                    case_io::SurfelRecords::Facets);
}

std::vector<SurfelFluidCellData>
ReadSurfelFluidCells(std::string const& directory, int box_id) {
  std::string const path = directory + "/Surfels";
  std::istringstream input(case_io::ReadBlock(path, box_id));
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(input.good(),
                                   "Could not read Surfel box file: " + path +
                                       "; check the case package contents.");
  BoxCounts const counts = ReadHeader(input, box_id, path);
  return ReadFluidCells(input, counts.fluid, path);
}

} // namespace lbm3d
