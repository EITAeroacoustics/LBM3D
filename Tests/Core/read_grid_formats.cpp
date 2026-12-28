// Single-process, CPU-only reader for small cross-format regression fixtures.
// Each ASCII block header is followed by nine native double arrays (x fastest).
#include <AMReX.H>
#include <AMReX_MultiFab.H>
#include <AMReX_PlotFileUtil.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <filesystem>
#if LBM_ENABLE_CGNS
#include <cgnslib.h>
#include <map>
#include <sstream>
#include <vector>
#endif
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
constexpr std::array<char const*, 9> fields{"rho",
                                            "ux",
                                            "uy",
                                            "uz",
                                            "fluid_fraction",
                                            "cell_kind",
                                            "fluid_valid",
                                            "refinement_level",
                                            "cell_width"};

void require(bool ok, char const* message) {
  if (!ok)
    throw std::runtime_error(message);
}

bool close_to(double a, double b) {
  return std::isfinite(a) && std::isfinite(b) &&
         std::abs(a - b) <= 32 * std::numeric_limits<double>::epsilon() *
                                std::max({1., std::abs(a), std::abs(b)});
}

void plotfile(std::ostream& out, std::string const& path) {
  static_assert(AMREX_SPACEDIM == 3 && sizeof(amrex::Real) == 8);
  amrex::PlotFileData plot(path);
  require(plot.spaceDim() == 3 && plot.coordSys() == 0 &&
              plot.finestLevel() >= 0,
          "Expected a Cartesian 3-D plotfile");
  require(plot.varNames().size() == fields.size() &&
              std::equal(fields.begin(), fields.end(), plot.varNames().begin()),
          "Incorrect plotfile field names or order");
  for (int lev = 0; lev <= plot.finestLevel(); ++lev) {
    auto const domain = plot.probDomain(lev);
    auto const dx = plot.cellSize(lev);
    for (int d = 0; d < 3; ++d)
      require(close_to(plot.probLo()[d] + dx[d] * domain.length(d),
                       plot.probHi()[d]),
              "Inconsistent plotfile extent");
    if (lev)
      require(plot.refRatio(lev - 1) == 2 &&
                  amrex::refine(plot.probDomain(lev - 1), 2) == domain,
              "Inconsistent AMR level domains");
    auto const data = plot.get(lev);
    require(data.nComp() == int(fields.size()) &&
                data.nGrowVect() == amrex::IntVect(0) &&
                data.ixType().cellCentered(),
            "Expected cell-centered data without ghost cells");
    for (amrex::MFIter it(data, false); it.isValid(); ++it) {
      auto const& box = it.validbox();
      require(domain.contains(box) && data[it].box() == box,
              "Invalid plotfile block bounds");
      out << plot.levelStep(0) << ' ' << plot.time() << ' ' << lev << ' '
          << plot.levelStep(lev) << ' ' << it.index();
      for (int d = 0; d < 3; ++d)
        out << ' ' << box.smallEnd(d) << ' ' << box.length(d) << ' '
            << plot.probLo()[d] + dx[d] * (box.smallEnd(d) - domain.smallEnd(d))
            << ' ' << dx[d];
      out << '\n';
      for (int f = 0; f < plot.nComp(); ++f)
        out.write(reinterpret_cast<char const*>(data[it].dataPtr(f)),
                  box.numPts() * sizeof(double));
    }
  }
}

#if LBM_ENABLE_CGNS
static_assert(sizeof(cgsize_t) == 8);

void check(int code) {
  if (code != CG_OK)
    throw std::runtime_error(cg_get_error());
}

// CGNS orders the powers as mass, length, time, temperature and angle.
void exponents(int file, int z, char const* parent, int index,
               std::array<double, 5> expected) {
  check(cg_goto(file, 1, "Zone_t", z, parent, 1, "DataArray_t", index, "end"));
  CGNS_ENUMT(DataType_t) type;
  int count;
  check(cg_exponents_info(&type));
  check(cg_nexponents(&count));
  require(type == CGNS_ENUMV(RealDouble) && count == 5,
          "Expected five FP64 dimensional exponents");
  std::array<double, 5> powers{};
  check(cg_exponents_read(powers.data()));
  require(powers == expected, "Incorrect CGNS dimensional exponents");
}

void zone(std::ostream& out, int file, int z, int step, double time) {
  char name[33]{};
  cgsize_t size[9]{};
  CGNS_ENUMT(ZoneType_t) type;
  check(cg_zone_type(file, 1, z, &type));
  require(type == CGNS_ENUMV(Structured), "Expected a structured zone");
  check(cg_zone_read(file, 1, z, name, size));
  int lev, block;
  char l, sep, b;
  std::istringstream id(name);
  require((id >> l >> lev >> sep >> b >> block) && l == 'L' && sep == '_' &&
              b == 'B' && id.eof() && lev >= 0 && block >= 0,
          "Invalid zone ID");
  check(cg_goto(file, 1, "Zone_t", z, "end"));
  int count;
  check(cg_ndescriptors(&count));
  std::map<std::string, std::string> text;
  for (int i = 1; i <= count; ++i) {
    char* value = nullptr;
    check(cg_descriptor_read(i, name, &value));
    bool inserted = text.emplace(name, value).second;
    check(cg_free(value));
    require(inserted, "Duplicate zone descriptor");
  }
  int lo[3], substep;
  std::istringstream origin(text.at("IndexOrigin")),
      clock(text.at("LevelStep"));
  require((origin >> lo[0] >> lo[1] >> lo[2]) && origin.eof() &&
              (clock >> substep) && clock.eof(),
          "Invalid integer zone descriptor");
  out << step << ' ' << time << ' ' << lev << ' ' << substep << ' ' << block;
  check(cg_ncoords(file, 1, z, &count));
  require(count == 3, "Expected three coordinates");
  cgsize_t n = 1;
  CGNS_ENUMT(DataType_t) precision;
  for (int d = 0; d < 3; ++d) {
    require(size[d] > 1 && size[d] - 1 == size[d + 3] && size[d + 6] == 0 &&
                size[d] <= std::numeric_limits<cgsize_t>::max() / n,
            "Invalid zone sizes");
    n *= size[d];
    check(cg_coord_info(file, 1, z, d + 1, &precision, name));
    require(precision == CGNS_ENUMV(RealDouble),
            "Invalid coordinate precision");
    exponents(file, z, "GridCoordinates_t", d + 1, {0, 1, 0, 0, 0});
  }
  std::vector<double> values(n);
  cgsize_t first[]{1, 1, 1}, stride = 1;
  for (int d = 0; d < 3; ++d) {
    std::string coord = std::string("Coordinate") + "XYZ"[d];
    check(cg_coord_read(file, 1, z, coord.c_str(), CGNS_ENUMV(RealDouble),
                        first, size, values.data()));
    double start = values[0];
    double dx = (values[(size[d] - 1) * stride] - start) / (size[d] - 1);
    for (cgsize_t i = 0; i < n; ++i)
      require(close_to(values[i], start + dx * ((i / stride) % size[d])),
              "Non-Cartesian or misordered vertices");
    out << ' ' << lo[d] << ' ' << size[d + 3] << ' ' << start << ' ' << dx;
    stride *= size[d];
  }
  out << '\n';
  check(cg_goto(file, 1, "Zone_t", z, "ZoneIterativeData_t", 1, "end"));
  CGNS_ENUMT(DataType_t) kind;
  cgsize_t shape[12]{};
  int dim;
  check(cg_array_info(1, name, &kind, &dim, shape));
  require(std::string(name) == "FlowSolutionPointers" && dim == 2 &&
              shape[0] == 32 && shape[1] == 1 && kind == CGNS_ENUMV(Character),
          "Missing flow solution pointer");
  char pointer[32];
  check(cg_array_read(1, pointer));
  require(std::string(pointer, 32) == "Solution" + std::string(24, ' '),
          "Wrong flow solution pointer");
  check(cg_nsols(file, 1, z, &count));
  CGNS_ENUMT(GridLocation_t) location;
  check(cg_sol_info(file, 1, z, 1, name, &location));
  require(count == 1 && std::string(name) == "Solution" &&
              location == CGNS_ENUMV(CellCenter),
          "Expected one cell-centered solution");
  constexpr std::array<char const*, 9> cgns_fields{
      "Density",     "VelocityX",        "VelocityY",
      "VelocityZ",   "fluid_fraction",   "cell_kind",
      "fluid_valid", "refinement_level", "cell_width"};
  check(cg_nfields(file, 1, z, 1, &count));
  require(count == int(fields.size()), "Wrong CGNS field count");
  for (int f = 1; f <= count; ++f) {
    check(cg_field_info(file, 1, z, 1, f, &precision, name));
    require(precision == CGNS_ENUMV(RealDouble), "Invalid field precision");
    // The library may enumerate arrays in a different order than the writer.
    std::string const field(name);
    if (field == "Density")
      exponents(file, z, "FlowSolution_t", f, {1, -3, 0, 0, 0});
    else if (field == "VelocityX" || field == "VelocityY" ||
             field == "VelocityZ")
      exponents(file, z, "FlowSolution_t", f, {0, 1, -1, 0, 0});
    check(cg_field_read(file, 1, z, 1, cgns_fields[f - 1],
                        CGNS_ENUMV(RealDouble), first, size + 3,
                        values.data()));
    out.write(reinterpret_cast<char const*>(values.data()),
              size[3] * size[4] * size[5] * sizeof(double));
  }
}

void shard(std::ostream& out, int file) {
  int type, count, cell, space;
  check(cg_get_file_type(file, &type));
  check(cg_nbases(file, &count));
  require(type == CG_FILE_ADF && count == 1, "Expected ADF with one base");
  char name[33]{};
  check(cg_base_read(file, 1, name, &cell, &space));
  require(std::string(name) == "ExaFlow" && cell == 3 && space == 3,
          "Invalid CGNS base");
  check(cg_goto(file, 1, "end"));
  CGNS_ENUMT(DataClass_t) data_class;
  check(cg_dataclass_read(&data_class));
  require(data_class == CGNS_ENUMV(NormalizedByUnknownDimensional),
          "Expected normalized CGNS data without an assumed SI scale");
  check(cg_biter_read(file, 1, name, &count));
  require(count == 1, "Expected one time per shard");
  check(cg_goto(file, 1, "BaseIterativeData_t", 1, "end"));
  check(cg_narrays(&count));
  double time = std::numeric_limits<double>::quiet_NaN();
  int step = -1;
  for (int i = 1; i <= count; ++i) {
    cgsize_t shape[12]{};
    int dim;
    CGNS_ENUMT(DataType_t) precision;
    check(cg_array_info(i, name, &precision, &dim, shape));
    require(dim == 1 && shape[0] == 1, "Incorrect time array size");
    if (std::string(name) == "TimeValues" &&
        precision == CGNS_ENUMV(RealDouble))
      check(cg_array_read(i, &time));
    else if (std::string(name) == "IterationValues" &&
             precision == CGNS_ENUMV(Integer))
      check(cg_array_read(i, &step));
  }
  require(step >= 0 && std::isfinite(time), "Missing iteration or time");
  check(cg_nzones(file, 1, &count));
  require(count > 0, "Empty CGNS shard");
  for (int z = 1; z <= count; ++z)
    zone(out, file, z, step, time);
}

void cgns(std::ostream& out, std::string const& path) {
  for (auto const& entry : std::filesystem::directory_iterator(path)) {
    if (entry.path().extension() != ".cgns")
      continue;
    int file;
    check(cg_open(entry.path().c_str(), CG_MODE_READ, &file));
    try {
      int precision;
      check(cg_precision(file, &precision));
      require(precision == 64, "Expected 64-bit CGNS zones");
      shard(out, file);
    } catch (...) {
      cg_close(file);
      throw;
    }
    check(cg_close(file));
  }
}
#endif
} // namespace

int main(int argc, char** argv) {
  amrex::Initialize(argc, argv, false);
  int result = 0;
  try {
    require(argc == 4 && amrex::ParallelDescriptor::NProcs() == 1,
            "Usage (serial): read_grid_formats FORMAT INPUT TEMPFILE");
    require(!std::filesystem::exists(std::filesystem::symlink_status(argv[3])),
            "Temporary file already exists");
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(argv[3], std::ios::binary);
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    std::string const format = argv[1];
    if (format == "plt")
      plotfile(out, argv[2]);
#if LBM_ENABLE_CGNS
    else if (format == "cgns")
      cgns(out, argv[2]);
#endif
    else
      throw std::runtime_error("Unsupported format " + format);
    out.close();
  } catch (std::exception const& e) {
    std::cerr << argv[0] << ": " << e.what() << '\n';
    result = 1;
  }
  amrex::Finalize();
  return result;
}
