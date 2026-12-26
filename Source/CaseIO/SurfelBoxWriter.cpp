#include "SurfelBoxWriter.H"
#include "SurfelPackagePrivate.H"
#include "BlockArchive.H"
#include "OwnedRecordIndex.H"
#include "GeneratedPackage.H"
#include <sstream>
#include <iomanip>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cfenv>
#include <charconv>
#include <cmath>
#include <locale>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

namespace lbm3d {
namespace {

std::string WriteFacets(SurfelBoxData const& box) {
  std::ostringstream output;
  constexpr int precision = 17;
  output << std::setprecision(precision);
  // Match defaultfloat only in the classic locale with round-to-nearest.
  // Leave signed zeros, subnormals and nonfinite values to the stream.
  bool const use_chars = output.getloc() == std::locale::classic() &&
                         std::fegetround() == FE_TONEAREST;
  auto number = [&](double value) -> std::ostream& {
    if (use_chars && std::isnormal(value)) {
      char text[32];
      auto const result = std::to_chars(text, text + sizeof(text), value,
                                        std::chars_format::general, precision);
      if (result.ec == std::errc{})
        return output.write(text, result.ptr - text);
    }
    return output << value;
  };
  output << surfel_package_detail::facet_version << ' ' << box.box_id << ' '
         << box.facets.size() << '\n';
  for (SurfelFacetData const& facet : box.facets) {
    output << facet.subcell_id;
    for (int coordinate : facet.surfel_cell) {
      output << ' ' << coordinate;
    }
    for (double coordinate : facet.normal) {
      output << ' ';
      number(coordinate);
    }
    output << ' ' << facet.vertices.size() << '\n';
    for (auto const& vertex : facet.vertices) {
      number(vertex[0]) << ' ';
      number(vertex[1]) << ' ';
      number(vertex[2]) << '\n';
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

static void WriteSurfelRecords(std::string const& directory,
                               std::span<SurfelBoxData const> local_boxes,
                               case_io::OwnedRecordIndex const& slots,
                               unsigned write_threads) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(write_threads > 0,
                                   "Surfel box writer needs a host thread.");
  auto const& layout = slots.layout;
  // Index construction has already rejected duplicate or foreign records.
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      local_boxes.size() == static_cast<std::size_t>(layout.Ids().size()),
      "Every locally owned grid box needs one Surfel box record.");
  int write_facets =
      std::any_of(local_boxes.begin(), local_boxes.end(),
                  [](SurfelBoxData const& box) { return !box.facets.empty(); });
  amrex::ParallelDescriptor::ReduceIntMax(write_facets);
  case_io::WriteArchive(
      directory + "/Surfels", layout,
      [&](int id) { return WriteBox(local_boxes[slots[id]]); }, write_threads);
  if (write_facets)
    case_io::WriteArchive(
        directory + "/SurfelFacets", layout,
        [&](int id) { return WriteFacets(local_boxes[slots[id]]); },
        write_threads);
}

void WriteSurfelBoxes(std::string const& directory,
                      amrex::BoxArray const& boxes,
                      amrex::DistributionMapping const& mapping,
                      std::vector<SurfelBoxData> const& local_boxes,
                      unsigned write_threads) {
  WriteSurfelRecords(directory, local_boxes,
                     case_io::OwnedRecordIndex(boxes, mapping, local_boxes),
                     write_threads);
}

void case_io::WriteGeneratedSurfels(std::string const& directory,
                                    SurfelLayout const& blocks,
                                    unsigned write_threads) {
  WriteSurfelRecords(
      directory, LocalRecords(blocks),
      OwnedRecordIndex(blocks.boxArray(), blocks.DistributionMap(), blocks),
      write_threads);
}
} // namespace lbm3d
