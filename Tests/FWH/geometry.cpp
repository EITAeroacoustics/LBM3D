#include "FwhGeometry.H"
#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <bit>
#include <fstream>
#include <iomanip>
#include <limits>
#include <algorithm>
#include <sstream>

namespace {
using namespace lbm3d::preprocess::fwh;
namespace mpi = amrex::ParallelDescriptor;

// Test-only order-independent fingerprints, not on-disk geometry IDs.
void Report(Surface const& surface) {
  std::uint64_t fingerprint = 0;
  amrex::Long patches[6]{};
  amrex::Long used = surface.facets.empty() ? 0 : 1;
  for (auto const& face : surface.facets) {
    std::uint64_t hash = 14695981039346656037ULL;
    auto add = [&](std::uint64_t bits) {
      hash = (hash ^ bits) * 1099511628211ULL;
    };
    add(face.id);
    add(face.patch);
    add(face.count);
    ++patches[face.patch];
    add(std::bit_cast<std::uint64_t>(face.area));
    for (int d = 0; d < 3; d++) {
      add(face.cell[d]);
      add(std::bit_cast<std::uint64_t>(face.centroid[d]));
      add(std::bit_cast<std::uint64_t>(face.normal[d]));
    }
    for (std::size_t i = 0; i < face.count; i++) {
      auto const& vertex =
          surface.vertices.at(surface.connectivity.at(face.first + i));
      add(vertex.id);
      for (double coordinate : vertex.position)
        add(std::bit_cast<std::uint64_t>(coordinate));
    }
    fingerprint ^= hash;
  }
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &fingerprint, 1, MPI_UINT64_T,
                               MPI_BXOR, mpi::Communicator()));
  mpi::ReduceLongSum(patches, 6);
  mpi::ReduceLongSum(used);
  double z_min = std::numeric_limits<double>::max(), z_max = -z_min;
  for (auto const& vertex : surface.vertices) {
    z_min = std::min(z_min, vertex.position[2]);
    z_max = std::max(z_max, vertex.position[2]);
  }
  mpi::ReduceRealMin(z_min);
  mpi::ReduceRealMax(z_max);
  std::ostringstream out;
  out << std::setprecision(17) << "FWH " << surface.request.name << " "
      << surface.global_count << " " << surface.global_area << " "
      << fingerprint << " " << used;
  for (auto count : patches)
    out << " " << count;
  for (auto bounds : {surface.requested, surface.actual, surface.shift})
    for (auto point : {bounds.lower, bounds.upper})
      for (double coordinate : point)
        out << " " << coordinate;
  out << " " << z_min << " " << z_max;
  amrex::Print() << out.str() << "\n";
}

void Run(std::string const& path, int level, int block_size, int x_low_shift) {
  std::ifstream file(path);
  if (!file)
    throw std::runtime_error("cannot read input");
  std::ostringstream text;
  text << file.rdbuf();
  auto config = lbm3d::input::ParseFwhPreprocess(path, text.str());
  auto const& params = config.base.parameters;
  if (level < 0 || level > 16 || block_size < 1)
    throw std::invalid_argument("bad test layout");
  amrex::IntVect size;
  Point lower, upper;
  for (int d = 0; d < 3; d++) {
    size[d] = std::stoi(params.at("amr.n_cell")[d]);
    lower[d] = std::stod(params.at("geometry.prob_lo")[d]);
    upper[d] = std::stod(params.at("geometry.prob_hi")[d]);
  }
  // Exercise the supplied candidate lattice in isolation. Final coverage
  // and stencil eligibility belong to the hierarchical preflight in F2.
  amrex::Box domain(amrex::IntVect(0), size - amrex::IntVect(1));
  domain.refine(1 << level);
  amrex::Geometry geometry(domain, amrex::RealBox(lower.data(), upper.data()),
                           0, {0, 0, 0});
  amrex::BoxArray boxes(domain);
  boxes.maxSize(block_size);
  amrex::DistributionMapping mapping(boxes);
  for (auto const& request : config.surfaces)
    Report(Build(request, level, geometry, boxes, mapping, {x_low_shift}));
}
} // namespace

int main(int argc, char** argv) {
  if (argc != 4 && argc != 5)
    return 2;
  std::string const path = argv[1];
  int const level = std::stoi(argv[2]), block_size = std::stoi(argv[3]);
  int count = 1;
  amrex::Initialize(count, argv);
  int status = 0;
  try {
    Run(path, level, block_size, argc == 5 ? std::stoi(argv[4]) : 0);
  } catch (std::exception const& error) {
    amrex::Print() << "FWH_ERROR " << error.what() << "\n";
    status = 1;
  }
  amrex::Finalize();
  return status;
}
