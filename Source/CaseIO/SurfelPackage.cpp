#include "SurfelPackage.H"
#include "BufferedTextOutput.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace lbm3d {
namespace {

constexpr char const* surfel_version = "LBM3D_SURFELS_V2";

std::string BoxPath(std::string const& directory, int box_id) {
  return directory + "/Surfels/Box_" + std::to_string(box_id);
}

void WriteBox(std::string const& path, SurfelBoxData const& box) {
  case_io::BufferedTextOutput output(path);
  if (!output.Good()) {
    throw std::runtime_error("Could not create Surfel box file: " + path);
  }
  output << surfel_version << ' ' << box.box_id << ' ' << box.fluid_cells.size()
         << ' ' << box.directions.size() << '\n';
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
  output.Close();
  if (!output.Good()) {
    throw std::runtime_error("Could not finish Surfel box file: " + path);
  }
}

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

} // namespace

void WriteSurfelBoxes(std::string const& directory,
                      amrex::BoxArray const& boxes,
                      amrex::DistributionMapping const& mapping,
                      std::vector<SurfelBoxData> const& local_boxes,
                      unsigned write_threads) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(write_threads > 0,
                                   "Surfel box writer needs a host thread.");
  int const rank = amrex::ParallelDescriptor::MyProc();
  std::vector<SurfelBoxData const*> owned_boxes;
  owned_boxes.reserve(local_boxes.size());
  for (SurfelBoxData const& box : local_boxes) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        box.box_id >= 0 && box.box_id < boxes.size() &&
            mapping[box.box_id] == rank,
        "Surfel box records must be owned by the writing rank.");
    owned_boxes.push_back(&box);
  }
  std::sort(owned_boxes.begin(), owned_boxes.end(),
            [](SurfelBoxData const* a, SurfelBoxData const* b) {
              return a->box_id < b->box_id;
            });
  std::size_t position = 0;
  for (int box_id = 0; box_id < boxes.size(); ++box_id) {
    if (mapping[box_id] == rank) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          position < owned_boxes.size() &&
              owned_boxes[position]->box_id == box_id,
          "Every locally owned grid box needs one Surfel box record.");
      ++position;
    }
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      position == owned_boxes.size(),
      "Surfel box records must be unique and owned by the writing rank.");
  if (amrex::ParallelDescriptor::IOProcessor()) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::filesystem::create_directory(directory + "/Surfels"),
        "Could not create Surfel data directory.");
  }
  amrex::ParallelDescriptor::Barrier();
  std::size_t const worker_count =
      std::min<std::size_t>(write_threads, owned_boxes.size());
  if (worker_count < 2) {
    for (SurfelBoxData const* box : owned_boxes) {
      WriteBox(BoxPath(directory, box->box_id), *box);
    }
  } else {
    std::atomic<std::size_t> next{0};
    std::atomic<bool> failed{false};
    std::mutex error_mutex;
    std::exception_ptr error;
    auto write_next = [&] {
      try {
        while (!failed.load(std::memory_order_relaxed)) {
          std::size_t const index = next.fetch_add(1);
          if (index >= owned_boxes.size()) {
            return;
          }
          SurfelBoxData const* box = owned_boxes[index];
          WriteBox(BoxPath(directory, box->box_id), *box);
        }
      } catch (...) {
        std::lock_guard<std::mutex> lock(error_mutex);
        if (!error) {
          error = std::current_exception();
          failed.store(true, std::memory_order_relaxed);
        }
      }
    };
    std::vector<std::thread> workers;
    try {
      for (std::size_t i = 1; i < worker_count; ++i) {
        workers.emplace_back(write_next);
      }
    } catch (...) {
      failed.store(true, std::memory_order_relaxed);
      for (auto& worker : workers) {
        worker.join();
      }
      throw;
    }
    write_next();
    for (auto& worker : workers) {
      worker.join();
    }
    if (error) {
      std::rethrow_exception(error);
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
  std::string const path = BoxPath(directory, box_id);
  std::ifstream input(path);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(input.good(),
                                   "Could not read Surfel box file: " + path +
                                       "; check the case package contents.");
  BoxCounts const counts = ReadHeader(input, box_id, path);
  return ReadFluidCells(input, counts.fluid, path);
}

} // namespace lbm3d
