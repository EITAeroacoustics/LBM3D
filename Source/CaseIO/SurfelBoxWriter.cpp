#include "SurfelBoxWriter.H"
#include "SurfelPackagePrivate.H"
#include "BlockArchive.H"
#include <sstream>
#include <iomanip>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <algorithm>
#include <cstddef>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

namespace lbm3d {
namespace {

std::string WriteFacets(SurfelBoxData const& box) {
  std::ostringstream output;
  output << std::setprecision(17);
  output << surfel_package_detail::facet_version << ' ' << box.box_id << ' '
         << box.facets.size() << '\n';
  for (SurfelFacetData const& facet : box.facets) {
    output << facet.subcell_id;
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
  if (!output)
    throw std::runtime_error("Failed to encode surface block");
  return std::move(output).str();
}

std::string WriteBox(SurfelBoxData const& box) {
  std::ostringstream output;
  output << std::setprecision(17);
  output << surfel_package_detail::eb_fluid_version << ' ' << box.box_id << ' '
         << box.fluid_cells.size() << ' ' << 0 << '\n';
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
  if (!output)
    throw std::runtime_error("Failed to encode surface block");
  return std::move(output).str();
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
  std::vector<SurfelBoxData const*> records(boxes.size());
  for (auto box : owned_boxes)
    records[box->box_id] = box;
  case_io::WriteArchive(
      directory + "/Surfels", mapping,
      [&](int id) { return WriteBox(*records[id]); }, write_threads);
  if (write_facets)
    case_io::WriteArchive(
        directory + "/SurfelFacets", mapping,
        [&](int id) { return WriteFacets(*records[id]); }, write_threads);
}
} // namespace lbm3d
