#include "ReflectedTransportPackage.H"
#include "ReflectedTransportPackagePrivate.H"

#include <fstream>
#include <locale>
#include <stdexcept>
#include <string>
#include <utility>

namespace lbm3d::case_io {
namespace {

using detail::BoxPath;
using detail::Canonicalize;
using detail::transport_version;
using detail::unit_system;

void ReadCell(std::istream& input, CellIndex& cell) {
  for (int& coordinate : cell) {
    input >> coordinate;
  }
}

void ReadPoint(std::istream& input, Point3& point) {
  for (double& coordinate : point) {
    input >> coordinate;
  }
}

void ReadMoment(std::istream& input, TransportMoment& moment) {
  input >> moment.volume;
  ReadPoint(input, moment.first_moment);
}

void ExpectRecord(std::istream& input, char expected) {
  char tag = 0;
  input >> tag;
  if (!input || tag != expected) {
    throw std::runtime_error("Invalid reflected transport record tag.");
  }
}

} // namespace

ReflectedTransportBoxData
ReadReflectedTransportBox(std::string const& directory, int level, int box_id) {
  std::ifstream input(BoxPath(directory, level, box_id));
  input.imbue(std::locale::classic());
  if (!input) {
    throw std::runtime_error("Could not read reflected transport box.");
  }
  std::string version;
  std::string units;
  ReflectedTransportBoxData box;
  std::size_t source_count = 0;
  std::size_t gradient_count = 0;
  input >> version >> units >> box.level >> box.box_id;
  ReadCell(input, box.box_lower);
  ReadCell(input, box.box_upper);
  ReadPoint(input, box.cell_size);
  input >> source_count >> gradient_count;
  if (!input || version != transport_version || units != unit_system ||
      box.level != level || box.box_id != box_id) {
    throw std::runtime_error("Invalid reflected transport box header.");
  }
  for (std::size_t index = 0; index < source_count; ++index) {
    ExpectRecord(input, 'S');
    TransportSourceData source;
    std::size_t target_count = 0;
    ReadCell(input, source.source_cell);
    input >> source.incoming_direction;
    ReadMoment(input, source.fluid);
    ReadMoment(input, source.hit);
    for (double& component : source.hit_second_moment) {
      input >> component;
    }
    input >> target_count;
    if (!input) {
      throw std::runtime_error("Incomplete reflected transport source.");
    }
    for (std::size_t target_index = 0; target_index < target_count;
         ++target_index) {
      ExpectRecord(input, 'T');
      TransportTargetData target;
      ReadCell(input, target.target_cell);
      input >> target.outgoing_direction;
      ReadMoment(input, target.moment);
      if (!input) {
        throw std::runtime_error("Incomplete reflected transport target.");
      }
      source.targets.push_back(std::move(target));
    }
    box.sources.push_back(std::move(source));
  }
  for (std::size_t index = 0; index < gradient_count; ++index) {
    ExpectRecord(input, 'G');
    GradientStencilData gradient;
    std::size_t neighbor_count = 0;
    ReadCell(input, gradient.source_cell);
    ReadPoint(input, gradient.source_coefficient);
    input >> neighbor_count;
    if (!input) {
      throw std::runtime_error("Incomplete population gradient stencil.");
    }
    for (std::size_t neighbor_index = 0; neighbor_index < neighbor_count;
         ++neighbor_index) {
      ExpectRecord(input, 'N');
      GradientNeighborData neighbor;
      ReadCell(input, neighbor.cell);
      ReadPoint(input, neighbor.coefficient);
      if (!input) {
        throw std::runtime_error("Incomplete population gradient neighbor.");
      }
      gradient.neighbors.push_back(std::move(neighbor));
    }
    box.gradients.push_back(std::move(gradient));
  }
  std::string extra;
  if (input >> extra) {
    throw std::runtime_error("Extra reflected transport box records.");
  }
  Canonicalize(box);
  return box;
}

} // namespace lbm3d::case_io
