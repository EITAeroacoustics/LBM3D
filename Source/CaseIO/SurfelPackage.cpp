#include "SurfelPackage.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <utility>

namespace lbm3d {
namespace {

constexpr char const* surfel_version = "LBM3D_SURFELS_V2";

std::string BoxPath(std::string const& directory, int box_id) {
  return directory + "/Surfels/Box_" + std::to_string(box_id);
}

void WriteBox(std::string const& path, SurfelBoxData const& box) {
  std::ofstream output(path);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(output.good(),
                                   "Could not create Surfel box file.");
  output << std::setprecision(17) << surfel_version << ' ' << box.box_id << ' '
         << box.fluid_cells.size() << ' ' << box.directions.size() << '\n';
  for (SurfelFluidCellData const& fluid : box.fluid_cells) {
    for (int cell : fluid.cell) {
      output << cell << ' ';
    }
    output << fluid.volume;
    for (double coordinate : fluid.centroid) {
      output << ' ' << coordinate;
    }
    output << '\n';
  }
  for (SurfelDirectionData const& direction : box.directions) {
    output << direction.triangle_id;
    for (int cell : direction.surfel_cell) {
      output << ' ' << cell;
    }
    output << ' ' << direction.incoming_direction;
    for (double coordinate : direction.centroid) {
      output << ' ' << coordinate;
    }
    for (double coordinate : direction.normal) {
      output << ' ' << coordinate;
    }
    output << ' ' << direction.area << ' ' << direction.supports.size() << '\n';
    for (SurfelOverlapData const& overlap : direction.supports) {
      for (int cell : overlap.source_cell) {
        output << cell << ' ';
      }
      output << overlap.volume;
      for (double coordinate : overlap.centroid) {
        output << ' ' << coordinate;
      }
      output << '\n';
    }
  }
  output.close();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(output.good(),
                                   "Could not finish Surfel box file.");
}

struct BoxCounts {
  std::size_t fluid = 0;
  std::size_t directions = 0;
};

BoxCounts ReadHeader(std::istream& input, int expected_box) {
  std::string version;
  int box_id = -1;
  BoxCounts counts;
  input >> version >> box_id >> counts.fluid >> counts.directions;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(input.good() && version == surfel_version &&
                                       box_id == expected_box,
                                   "Surfel box file has an invalid header.");
  return counts;
}

std::vector<SurfelFluidCellData> ReadFluidCells(std::istream& input,
                                                std::size_t count) {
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
    bool valid =
        input.good() && std::isfinite(fluid.volume) && fluid.volume >= 0.0;
    for (double coordinate : fluid.centroid) {
      valid = valid && std::isfinite(coordinate);
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        valid, "Surfel fluid-cell record is incomplete or invalid.");
    cells.push_back(fluid);
  }
  return cells;
}

SurfelBoxData ReadBox(std::string const& path, int expected_box) {
  std::ifstream input(path);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(input.good(),
                                   "Could not read Surfel box file.");
  BoxCounts const counts = ReadHeader(input, expected_box);
  SurfelBoxData box{expected_box, ReadFluidCells(input, counts.fluid), {}};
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
        input.good() && direction.incoming_direction > 0 &&
            direction.incoming_direction < 19 &&
            std::isfinite(direction.area) && direction.area > 0.0 &&
            support_count > 0 && support_count <= 4,
        "Surfel direction record is incomplete or invalid.");
    for (double coordinate : direction.centroid) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(coordinate),
                                       "Surfel centroid must be finite.");
    }
    for (double coordinate : direction.normal) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(coordinate),
                                       "Surfel normal must be finite.");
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
      bool valid =
          input.good() && std::isfinite(overlap.volume) && overlap.volume > 0.0;
      for (double coordinate : overlap.centroid) {
        valid = valid && std::isfinite(coordinate);
      }
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          valid, "Surfel overlap record is incomplete or invalid.");
      direction.supports.push_back(overlap);
    }
    box.directions.push_back(std::move(direction));
  }
  return box;
}

} // namespace

void WriteSurfelBoxes(std::string const& directory,
                      amrex::BoxArray const& boxes,
                      amrex::DistributionMapping const& mapping,
                      std::vector<SurfelBoxData> const& local_boxes) {
  int const rank = amrex::ParallelDescriptor::MyProc();
  std::vector<SurfelBoxData const*> by_id(boxes.size(), nullptr);
  for (SurfelBoxData const& box : local_boxes) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        box.box_id >= 0 && box.box_id < boxes.size() &&
            mapping[box.box_id] == rank && by_id[box.box_id] == nullptr,
        "Surfel box records must be unique and owned by the writing rank.");
    by_id[box.box_id] = &box;
  }
  if (amrex::ParallelDescriptor::IOProcessor()) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::filesystem::create_directory(directory + "/Surfels"),
        "Could not create Surfel data directory.");
  }
  amrex::ParallelDescriptor::Barrier();
  for (int box_id = 0; box_id < boxes.size(); ++box_id) {
    if (mapping[box_id] == rank) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          by_id[box_id] != nullptr,
          "Every locally owned grid box needs a Surfel box record.");
      WriteBox(BoxPath(directory, box_id), *by_id[box_id]);
    }
  }
  amrex::ParallelDescriptor::Barrier();
}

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

std::vector<SurfelFluidCellData>
ReadSurfelFluidCells(std::string const& directory, int box_id) {
  std::ifstream input(BoxPath(directory, box_id));
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(input.good(),
                                   "Could not read Surfel box file.");
  BoxCounts const counts = ReadHeader(input, box_id);
  return ReadFluidCells(input, counts.fluid);
}

} // namespace lbm3d
