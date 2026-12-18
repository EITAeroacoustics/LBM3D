#include <algorithm>
#include "BlockArchive.H"
#include <sstream>
#include "SurfelPackage.H"
#include "SurfelPackagePrivate.H"

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>

#include <cmath>
#include <cstddef>
#include <string>
#include <utility>

namespace lbm3d {
namespace {

SurfelBoxData ReadBox(std::string const& path, int expected_box,
                      std::string const& data) {
  std::istringstream input(data);
  std::string version;
  int box_id = -1;
  // The last field is reserved and must be zero in V23.
  std::size_t count = 0, reserved = 0;
  input >> version >> box_id >> count >> reserved;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      static_cast<bool>(input) &&
          version == surfel_package_detail::eb_fluid_version && reserved == 0 &&
          box_id == expected_box,
      "Surfel box file has an invalid header: " + path);
  SurfelBoxData box{expected_box, {}, {}};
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
    box.fluid_cells.push_back(fluid);
  }
  std::string extra;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !(input >> extra), "Surfel box file has extra records: " + path);
  return box;
}

SurfelBoxData ReadFacetBox(std::string const& path, int expected_box,
                           std::string const& data) {
  std::istringstream input(data);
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

std::vector<SurfelBoxData> ReadBoxes(std::string const& path,
                                     amrex::BoxArray const& boxes,
                                     amrex::DistributionMapping const& mapping,
                                     decltype(ReadBox)& decode) {
  AMREX_ALWAYS_ASSERT(boxes.size() == mapping.size());
  std::vector<SurfelBoxData> local_boxes;
  case_io::ReadArchive(path, mapping, [&](int id, std::string const& data) {
    local_boxes.push_back(decode(path, id, data));
  });
  std::sort(local_boxes.begin(), local_boxes.end(),
            [](auto const& a, auto const& b) { return a.box_id < b.box_id; });
  return local_boxes;
}

} // namespace

std::vector<SurfelBoxData>
ReadSurfelBoxes(std::string const& directory, amrex::BoxArray const& boxes,
                amrex::DistributionMapping const& mapping) {
  return ReadBoxes(directory + "/Surfels", boxes, mapping, ReadBox);
}

std::vector<SurfelBoxData>
ReadSurfelFacetBoxes(std::string const& directory, amrex::BoxArray const& boxes,
                     amrex::DistributionMapping const& mapping) {
  return ReadBoxes(directory + "/SurfelFacets", boxes, mapping, ReadFacetBox);
}

} // namespace lbm3d
