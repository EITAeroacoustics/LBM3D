#include "ReflectedTransportBoxWriter.H"
#include "ReflectedTransportPackagePrivate.H"
#include "BufferedTextOutput.H"

#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>

namespace lbm3d::case_io {
namespace {

using detail::BoxPath;
using detail::Canonicalize;
using detail::transport_version;
using detail::unit_system;

void WriteCell(BufferedTextOutput& output, CellIndex const& cell) {
  for (int const coordinate : cell) {
    output << ' ' << coordinate;
  }
}

void WritePoint(BufferedTextOutput& output, Point3 const& point) {
  for (double const coordinate : point) {
    output << ' ' << coordinate;
  }
}

void WriteMoment(BufferedTextOutput& output, TransportMoment const& moment) {
  output << ' ' << moment.volume;
  WritePoint(output, moment.first_moment);
}

} // namespace

void WriteReflectedTransportBox(std::string const& directory,
                                ReflectedTransportBoxData box) {
  Canonicalize(box);
  std::filesystem::path const path = BoxPath(directory, box.level, box.box_id);
  std::filesystem::create_directories(path.parent_path());
  std::filesystem::path temporary = path;
  temporary += ".tmp";
  BufferedTextOutput output(temporary.string());
  if (!output.Good()) {
    throw std::runtime_error("Could not create reflected transport box.");
  }
  output << transport_version << ' ' << unit_system << ' ' << box.level << ' '
         << box.box_id;
  WriteCell(output, box.box_lower);
  WriteCell(output, box.box_upper);
  WritePoint(output, box.cell_size);
  output << ' ' << box.sources.size() << ' ' << box.gradients.size() << '\n';
  for (TransportSourceData const& source : box.sources) {
    output << 'S';
    WriteCell(output, source.source_cell);
    output << ' ' << source.incoming_direction;
    WriteMoment(output, source.fluid);
    WriteMoment(output, source.hit);
    WritePoint(output,
               {source.hit_second_moment[0], source.hit_second_moment[1],
                source.hit_second_moment[2]});
    WritePoint(output,
               {source.hit_second_moment[3], source.hit_second_moment[4],
                source.hit_second_moment[5]});
    output << ' ' << source.targets.size() << '\n';
    for (TransportTargetData const& target : source.targets) {
      output << 'T';
      WriteCell(output, target.target_cell);
      output << ' ' << target.outgoing_direction;
      WriteMoment(output, target.moment);
      output << '\n';
    }
  }
  for (GradientStencilData const& gradient : box.gradients) {
    output << 'G';
    WriteCell(output, gradient.source_cell);
    WritePoint(output, gradient.source_coefficient);
    output << ' ' << gradient.neighbors.size() << '\n';
    for (GradientNeighborData const& neighbor : gradient.neighbors) {
      output << 'N';
      WriteCell(output, neighbor.cell);
      WritePoint(output, neighbor.coefficient);
      output << '\n';
    }
  }
  output.Close();
  if (!output.Good()) {
    throw std::runtime_error("Could not finish reflected transport box.");
  }
  std::filesystem::rename(temporary, path);
}

} // namespace lbm3d::case_io
