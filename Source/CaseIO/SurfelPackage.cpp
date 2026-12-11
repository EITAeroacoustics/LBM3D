#include "SurfelPackage.H"
#include "SurfelPackagePrivate.H"

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_ParallelDescriptor.H>

#include <cmath>
#include <cstddef>
#include <fstream>
#include <string>
#include <utility>

namespace lbm3d {
namespace {

using surfel_package_detail::BoxPath;
using surfel_package_detail::FacetPath;
using surfel_package_detail::surfel_version;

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
      static_cast<bool>(input) && version == surfel_version &&
          box_id == expected_box,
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

SurfelBoxData ReadBox(std::string const& path, int expected_box) {
  std::ifstream input(path);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(input.good(),
                                   "Could not read Surfel box file: " + path +
                                       "; check the case package contents.");
  BoxCounts const counts = ReadHeader(input, expected_box, path);
  SurfelBoxData box{
      expected_box, ReadFluidCells(input, counts.fluid, path), {}};
  for (std::size_t index = 0; index < counts.directions; ++index) {
    SurfelDirectionData direction;
    std::size_t support_count = 0;
    input >> direction.triangle_id;
    for (int& cell : direction.surfel_cell) {
      input >> cell;
    }
    input >> direction.incoming_direction;
    for (double& coordinate : direction.centroid) {
      input >> coordinate;
    }
    for (double& coordinate : direction.normal) {
      input >> coordinate;
    }
    input >> direction.area >> support_count;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        static_cast<bool>(input) && direction.incoming_direction > 0 &&
            direction.incoming_direction < 19 &&
            std::isfinite(direction.area) && direction.area > 0.0 &&
            support_count > 0 && support_count <= 4,
        "Surfel direction record " + std::to_string(index) +
            " is incomplete or invalid: " + path);
    for (double coordinate : direction.centroid) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          std::isfinite(coordinate), "Surfel centroid must be finite: " + path);
    }
    for (double coordinate : direction.normal) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(coordinate),
                                       "Surfel normal must be finite: " + path);
    }
    for (std::size_t support = 0; support < support_count; ++support) {
      SurfelOverlapData overlap;
      for (int& cell : overlap.source_cell) {
        input >> cell;
      }
      input >> overlap.volume;
      for (double& coordinate : overlap.centroid) {
        input >> coordinate;
      }
      bool valid = static_cast<bool>(input) && std::isfinite(overlap.volume) &&
                   overlap.volume > 0.0;
      for (double coordinate : overlap.centroid) {
        valid = valid && std::isfinite(coordinate);
      }
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          valid, "Surfel overlap record " + std::to_string(support) +
                     " is incomplete or invalid: " + path);
      direction.supports.push_back(overlap);
    }
    box.directions.push_back(std::move(direction));
  }
  std::string extra;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !(input >> extra), "Surfel box file has extra records: " + path);
  return box;
}

SurfelBoxData ReadFacetBox(std::string const& path, int expected_box) {
  std::ifstream input(path);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      input.good(), "Could not read Surfel facet geometry: " + path +
                        "; regenerate the case package with the current "
                        "preprocessor before requesting surface density.");
  std::string version;
  int box_id = -1;
  std::size_t facet_count = 0;
  input >> version >> box_id >> facet_count;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      static_cast<bool>(input) && version == "LBM3D_SURFEL_FACETS_V1" &&
          box_id == expected_box,
      "Invalid Surfel facet geometry header: " + path);
  SurfelBoxData box{expected_box, {}, {}, {}};
  box.facets.reserve(facet_count);
  for (std::size_t index = 0; index < facet_count; ++index) {
    SurfelFacetData facet;
    std::size_t vertex_count = 0;
    input >> facet.triangle_id;
    for (int& coordinate : facet.surfel_cell) {
      input >> coordinate;
    }
    for (double& coordinate : facet.normal) {
      input >> coordinate;
    }
    input >> vertex_count;
    bool valid = static_cast<bool>(input) && vertex_count >= 3;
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
ReadSurfelBoxes(std::string const& directory, amrex::BoxArray const& boxes,
                amrex::DistributionMapping const& mapping) {
  int const rank = amrex::ParallelDescriptor::MyProc();
  std::vector<SurfelBoxData> local_boxes;
  for (int box_id = 0; box_id < boxes.size(); ++box_id) {
    if (mapping[box_id] == rank) {
      local_boxes.push_back(ReadBox(BoxPath(directory, box_id), box_id));
    }
  }
  return local_boxes;
}

std::vector<SurfelBoxData>
ReadSurfelFacetBoxes(std::string const& directory, amrex::BoxArray const& boxes,
                     amrex::DistributionMapping const& mapping) {
  int const rank = amrex::ParallelDescriptor::MyProc();
  std::vector<SurfelBoxData> local_boxes;
  for (int box_id = 0; box_id < boxes.size(); ++box_id) {
    if (mapping[box_id] == rank) {
      local_boxes.push_back(ReadFacetBox(FacetPath(directory, box_id), box_id));
    }
  }
  return local_boxes;
}

std::vector<SurfelFluidCellData>
ReadSurfelFluidCells(std::string const& directory, int box_id) {
  std::string const path = BoxPath(directory, box_id);
  std::ifstream input(path);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(input.good(),
                                   "Could not read Surfel box file: " + path +
                                       "; check the case package contents.");
  BoxCounts const counts = ReadHeader(input, box_id, path);
  return ReadFluidCells(input, counts.fluid, path);
}

} // namespace lbm3d
