#include "SurfelBoxWriter.H"
#include "SurfelPackagePrivate.H"
#include "BlockArchive.H"
#include "OwnedRecordIndex.H"
#include <sstream>
#include <iomanip>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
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
  auto const slots = case_io::OwnedRecordIndex(boxes, mapping, local_boxes);
  for (int id = 0; id < boxes.size(); ++id)
    if (mapping[id] == rank)
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          slots[id] != local_boxes.size(),
          "Every locally owned grid box needs one Surfel box record.");
  int write_facets =
      std::any_of(local_boxes.begin(), local_boxes.end(),
                  [](SurfelBoxData const& box) { return !box.facets.empty(); });
  amrex::ParallelDescriptor::ReduceIntMax(write_facets);
  case_io::WriteArchive(
      directory + "/Surfels", mapping,
      [&](int id) { return WriteBox(local_boxes[slots[id]]); }, write_threads);
  if (write_facets)
    case_io::WriteArchive(
        directory + "/SurfelFacets", mapping,
        [&](int id) { return WriteFacets(local_boxes[slots[id]]); },
        write_threads);
}
} // namespace lbm3d
