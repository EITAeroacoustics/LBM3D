#include "SurfelBoxWriter.H"
#include "SurfelPackagePrivate.H"
#include "BufferedTextOutput.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace lbm3d {
namespace {

using surfel_package_detail::BoxPath;
using surfel_package_detail::FacetPath;
using surfel_package_detail::surfel_version;

void WriteFacets(std::string const& path, SurfelBoxData const& box) {
  case_io::BufferedTextOutput output(path);
  if (!output.Good()) {
    throw std::runtime_error("Could not create Surfel facet file: " + path);
  }
  output << "LBM3D_SURFEL_FACETS_V1 " << box.box_id << ' ' << box.facets.size()
         << '\n';
  for (SurfelFacetData const& facet : box.facets) {
    output << facet.triangle_id;
    for (int coordinate : facet.surfel_cell) {
      output << ' ' << coordinate;
    }
    for (double coordinate : facet.normal) {
      output << ' ' << coordinate;
    }
    output << ' ' << facet.vertices.size() << '\n';
    for (auto const& vertex : facet.vertices) {
      output << vertex[0] << ' ' << vertex[1] << ' ' << vertex[2] << '\n';
    }
  }
  output.Close();
  if (!output.Good()) {
    throw std::runtime_error("Could not finish Surfel facet file: " + path);
  }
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
  int write_facets = std::any_of(
      owned_boxes.begin(), owned_boxes.end(),
      [](SurfelBoxData const* box) { return !box->facets.empty(); });
  int const mpi_status =
      MPI_Allreduce(MPI_IN_PLACE, &write_facets, 1, MPI_INT, MPI_MAX,
                    amrex::ParallelDescriptor::Communicator());
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      mpi_status == MPI_SUCCESS,
      "MPI_Allreduce failed for Surfel facet package output.");
  if (amrex::ParallelDescriptor::IOProcessor()) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::filesystem::create_directory(directory + "/Surfels"),
        "Could not create Surfel data directory.");
    if (write_facets) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          std::filesystem::create_directory(directory + "/SurfelFacets"),
          "Could not create Surfel facet directory.");
    }
  }
  amrex::ParallelDescriptor::Barrier();
  std::size_t const worker_count =
      std::min<std::size_t>(write_threads, owned_boxes.size());
  if (worker_count < 2) {
    for (SurfelBoxData const* box : owned_boxes) {
      WriteBox(BoxPath(directory, box->box_id), *box);
      if (write_facets) {
        WriteFacets(FacetPath(directory, box->box_id), *box);
      }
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
          if (write_facets) {
            WriteFacets(FacetPath(directory, box->box_id), *box);
          }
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

} // namespace lbm3d
