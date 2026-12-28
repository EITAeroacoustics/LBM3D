#include "GridStaging.H"
#include "ScientificFields.H"
#include "FieldBuffer.H"
#include <ArrayCapacity.H>
#include <CollectiveCallback.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <cgnslib.h>
#include <array>
#include <iterator>
#include <filesystem>
#include <vector>
#include <stdexcept>
#include <string>

namespace lbm3d {
namespace {
namespace fs = std::filesystem;
static_assert(sizeof(cgsize_t) == 8, "CGNS requires 64-bit indexing");
// Standard CGNS names allow readers to reconstruct one vector.
constexpr auto names = [] {
  auto result = GridFields{}.ComponentNames();
  result[0] = "Density";
  result[1] = "VelocityX";
  result[2] = "VelocityY";
  result[3] = "VelocityZ";
  return result;
}();

void Check(int status, char const* what) {
  if (status != CG_OK)
    throw std::runtime_error(std::string("CGNS ") + what + ": " +
                             cg_get_error());
}

// Exponents of the dimensional counterpart, before normalization.
// CGNS order: mass, length, time, temperature, angle. No SI scale is implied.
void Exponents(int file, int base, int zone, char const* parent, int node,
               int index, std::array<double, 5> powers) {
  Check(cg_goto(file, base, "Zone_t", zone, parent, node, "DataArray_t", index,
                "end"),
        "array node");
  Check(cg_exponents_write(CGNS_ENUMV(RealDouble), powers.data()),
        "dimensional exponents");
}

int WriteBase(int file, VolumeLevel const& coarse) {
  int base;
  Check(cg_base_write(file, "ExaFlow", 3, 3, &base), "base");
  Check(cg_goto(file, base, "end"), "base node");
  Check(cg_dataclass_write(CGNS_ENUMV(NormalizedByUnknownDimensional)),
        "lattice units");
  Check(cg_descriptor_write("Units",
                            "ExaFlow lattice coordinates, time, density "
                            "and velocity. No conversion to SI."),
        "unit convention");
  Check(cg_simulation_type_write(file, base, CGNS_ENUMV(TimeAccurate)),
        "simulation type");
  Check(cg_biter_write(file, base, "TimeIterValues", 1), "base iteration");
  Check(cg_goto(file, base, "BaseIterativeData_t", 1, "end"), "time node");
  constexpr cgsize_t one = 1;
  Check(cg_array_write("TimeValues", CGNS_ENUMV(RealDouble), 1, &one,
                       &coarse.time),
        "time");
  Check(cg_array_write("IterationValues", CGNS_ENUMV(Integer), 1, &one,
                       &coarse.step),
        "coarse step");
  return base;
}

int WriteZone(int file, int base, VolumeLevel const& grid, int level, int id,
              double* scratch) {
  auto const box = grid.boxes[id];
  auto const& geom = grid.geometry;
  auto const name = "L" + std::to_string(level) + "_B" + std::to_string(id);
  cgsize_t size[9]{};
  for (int d = 0; d < 3; ++d) {
    size[d + 3] = box.length(d);
    size[d] = size[d + 3] + 1;
  }
  int zone;
  Check(cg_zone_write(file, base, name.c_str(), size, CGNS_ENUMV(Structured),
                      &zone),
        "structured zone");
  Check(cg_goto(file, base, "Zone_t", zone, "end"), "zone node");
  auto const origin = std::to_string(box.smallEnd(0)) + " " +
                      std::to_string(box.smallEnd(1)) + " " +
                      std::to_string(box.smallEnd(2));
  Check(cg_descriptor_write("IndexOrigin", origin.c_str()), "index origin");
  Check(cg_descriptor_write("LevelStep", std::to_string(grid.step).c_str()),
        "level step");

  // Vertex count <= 8 * cells. Reuse the nine-column buffer before packing
  // the first tile. Index coordinates are relative to the domain, not zero.
  constexpr char const* coords[]{"CoordinateX", "CoordinateY", "CoordinateZ"};
  for (int d = 0; d < 3; ++d) {
    auto const start = cgsize_t(box.smallEnd(d)) - geom.Domain().smallEnd(d);
    cgsize_t const stride = d == 0 ? 1 : d == 1 ? size[0] : size[0] * size[1];
    for (cgsize_t i = 0; i < size[0] * size[1] * size[2]; ++i) {
      auto const offset = start + i / stride % size[d];
      scratch[i] = geom.ProbLo(d) + double(offset) * geom.CellSize(d);
    }
    int index;
    Check(cg_coord_write(file, base, zone, CGNS_ENUMV(RealDouble), coords[d],
                         scratch, &index),
          coords[d]);
    Exponents(file, base, zone, "GridCoordinates_t", 1, index, {0, 1, 0, 0, 0});
  }
  Check(cg_ziter_write(file, base, zone, "ZoneIterValues"), "zone iteration");
  Check(cg_goto(file, base, "Zone_t", zone, "ZoneIterativeData_t", 1, "end"),
        "solution node");
  constexpr cgsize_t shape[]{32, 1};
  std::string pointer = "Solution";
  pointer.resize(32, ' ');
  Check(cg_array_write("FlowSolutionPointers", CGNS_ENUMV(Character), 2, shape,
                       pointer.data()),
        "solution pointer");
  return zone;
}

void WriteBlocks(int file, std::span<VolumeLevel const> levels,
                 VolumeSamples const& sample, double* scratch, int rank) {
  auto const base = WriteBase(file, levels.front());
  int zone = 0;
  detail::PackVolume(
      levels, sample, rank,
      [&](int lev, int id) {
        zone = WriteZone(file, base, levels[lev], lev, id, scratch);
        return scratch;
      },
      [&](std::size_t cells) {
        int solution;
        Check(cg_sol_write(file, base, zone, "Solution", CGNS_ENUMV(CellCenter),
                           &solution),
              "cell solution");
        for (std::size_t c = 0; c < names.size(); ++c) {
          int index;
          Check(cg_field_write(file, base, zone, solution,
                               CGNS_ENUMV(RealDouble), names[c],
                               scratch + c * cells, &index),
                names[c]);
          if (c < 4) {
            constexpr std::array<double, 5> density{1, -3, 0, 0, 0},
                velocity{0, 1, -1, 0, 0};
            Exponents(file, base, zone, "FlowSolution_t", solution, index,
                      c == 0 ? density : velocity);
          }
        }
      });
}

void WriteShard(std::string const& path, std::span<VolumeLevel const> levels,
                VolumeSamples const& sample, int rank, std::size_t bytes) {
  if (!bytes) {
    sample([](VolumeTile const&) {
      throw std::runtime_error("Unexpected CGNS tile on empty owner");
    });
    return;
  }
  FieldBuffer<double> buffer;
  auto* scratch = buffer.ForWrite(bytes / sizeof(double));

  // Never pass a public path to CG_MODE_WRITE: the library can truncate it.
  auto const target =
      fs::path(path) / ("rank_" + std::to_string(rank) + ".cgns");
  auto const staging = fs::path(target.string() + ".partial");
  if (fs::exists(fs::symlink_status(target)) || !fs::create_directory(staging))
    throw std::runtime_error("Cannot claim CGNS shard " + target.string());
  auto const tmp = staging / "data.cgns";
  Check(cg_set_file_type(CG_FILE_ADF), "ADF driver");
  int file;
  Check(cg_open(tmp.c_str(), CG_MODE_WRITE, &file), "open");
  try {
    int precision;
    Check(cg_precision(file, &precision), "index precision");
    if (precision != 64)
      throw std::runtime_error("CGNS library requires 64-bit indices");
    int type;
    Check(cg_get_file_type(file, &type), "driver");
    if (type != CG_FILE_ADF)
      throw std::runtime_error("Expected CGNS ADF driver");
    WriteBlocks(file, levels, sample, scratch, rank);
  } catch (...) {
    Check(cg_close(file), "close after failed write");
    throw;
  }
  Check(cg_close(file), "close");
  fs::create_hard_link(tmp, target);
  fs::remove(tmp);
  fs::remove(staging);
}
} // namespace

void WriteGridCgns(std::string const& path, std::span<VolumeLevel const> levels,
                   VolumeSamples const& sample, std::size_t max_bytes) {
  auto const comm = amrex::ParallelDescriptor::Communicator();
  int const rank = amrex::ParallelDescriptor::MyProc();
  int const step = levels.empty() ? -1 : levels.front().step;
  std::size_t bytes = 0;
  std::vector<unsigned char> owners;
  detail::CollectiveCallback(comm, "CGNS preflight", step, [&] {
    bytes = detail::StagingBytes(levels, rank, VolumeFormat::Cgns);
    if (amrex::ParallelDescriptor::IOProcessor()) {
      owners.resize(amrex::ParallelDescriptor::NProcs());
      for (auto const& grid : levels)
        for (int id = 0; id < grid.boxes.size(); ++id)
          owners.at(grid.mapping[id]) = 1;
    }
    if (bytes > ArrayCapacity::limit || bytes > max_bytes)
      throw std::runtime_error(
          "CGNS staging budget exceeded: " + std::to_string(bytes) + " > " +
          std::to_string(max_bytes));
  });
  detail::CollectiveCallback(comm, "CGNS shard", step, [&] {
    amrex::AllPrint() << "LBM_CGNS rank=" << rank << " staging_bytes=" << bytes
                      << " max_staging_bytes=" << max_bytes << '\n';
    WriteShard(path, levels, sample, rank, bytes);
  });
  detail::CollectiveCallback(comm, "CGNS verification", step, [&] {
    if (owners.empty())
      return;
    // The expected names below are mandatory. Reject any additional entry,
    // including out-of-range ranks that a directory reader would pick up.
    std::ptrdiff_t expected = 0;
    for (std::size_t i = 0; i < owners.size(); ++i) {
      if (!owners[i])
        continue;
      ++expected;
      auto const shard =
          fs::path(path) / ("rank_" + std::to_string(i) + ".cgns");
      auto const status = fs::symlink_status(shard);
      if (!fs::is_regular_file(status) || !fs::file_size(shard))
        throw std::runtime_error("Unexpected or missing CGNS shard " +
                                 shard.string());
    }
    if (std::distance(fs::directory_iterator(path), fs::directory_iterator{}) !=
        expected)
      throw std::runtime_error("Unexpected CGNS frame contents " + path);
  });
}
} // namespace lbm3d
