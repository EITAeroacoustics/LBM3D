#include <CasePackage.H>
#include <SurfelPackage.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <mpi.h>

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <string>

namespace {

std::uint64_t Mix(std::uint64_t hash, std::uint64_t value) {
  return (hash ^ value) * 1099511628211ULL;
}

std::uint64_t Bits(double value) {
  std::uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

struct Summary {
  long long boxes = 0;
  long long directions = 0;
  long long supports = 0;
  std::uint64_t hash = 0;
};

Summary Summarize(std::vector<lbm3d::SurfelBoxData> const& local) {
  Summary result;
  result.boxes = local.size();
  for (auto const& box : local) {
    result.directions += box.directions.size();
    for (auto const& direction : box.directions) {
      assert(direction.incoming_direction > 0 &&
             direction.incoming_direction < 19);
      assert(std::isfinite(direction.area) && direction.area > 0.0);
      std::uint64_t hash = Mix(14695981039346656037ULL, box.box_id);
      hash = Mix(hash, direction.triangle_id);
      for (int cell : direction.surfel_cell) {
        hash = Mix(hash, static_cast<std::uint64_t>(cell));
      }
      hash = Mix(hash, direction.incoming_direction);
      for (double value : direction.centroid) {
        hash = Mix(hash, Bits(value));
      }
      for (double value : direction.normal) {
        hash = Mix(hash, Bits(value));
      }
      hash = Mix(hash, Bits(direction.area));
      result.supports += direction.supports.size();
      for (auto const& support : direction.supports) {
        assert(std::isfinite(support.volume) && support.volume > 0.0);
        for (int cell : support.source_cell) {
          hash = Mix(hash, static_cast<std::uint64_t>(cell));
        }
        hash = Mix(hash, Bits(support.volume));
        for (double value : support.centroid) {
          hash = Mix(hash, Bits(value));
        }
      }
      result.hash ^= hash;
    }
  }
  Summary global;
  long long local_counts[3]{result.boxes, result.directions, result.supports};
  long long global_counts[3]{};
  MPI_Allreduce(local_counts, global_counts, 3, MPI_LONG_LONG, MPI_SUM,
                amrex::ParallelDescriptor::Communicator());
  MPI_Allreduce(&result.hash, &global.hash, 1, MPI_UINT64_T, MPI_BXOR,
                amrex::ParallelDescriptor::Communicator());
  global.boxes = global_counts[0];
  global.directions = global_counts[1];
  global.supports = global_counts[2];
  return global;
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    std::string directory;
    amrex::ParmParse("package").get("path", directory);
    auto const package = lbm3d::ReadCasePackage(directory);
    assert(package.has_surfels);
    auto const mapping = lbm3d::SelectCaseMapping(package);
    auto const original =
        Summarize(lbm3d::ReadSurfelBoxes(directory, package.boxes, mapping));
    amrex::Vector<int> owners = mapping.ProcessorMap();
    for (int& owner : owners) {
      owner = (owner + 1) % amrex::ParallelDescriptor::NProcs();
    }
    amrex::DistributionMapping const alternate(owners);
    auto const remapped =
        Summarize(lbm3d::ReadSurfelBoxes(directory, package.boxes, alternate));
    assert(original.boxes == package.boxes.size());
    assert(original.directions > 0 && original.supports > 0);
    assert(original.boxes == remapped.boxes);
    assert(original.directions == remapped.directions);
    assert(original.supports == remapped.supports);
    assert(original.hash == remapped.hash);
    amrex::Print() << "SURFEL_PACKAGE ranks="
                   << amrex::ParallelDescriptor::NProcs()
                   << " boxes=" << original.boxes
                   << " directions=" << original.directions
                   << " supports=" << original.supports << " hash=" << std::hex
                   << original.hash << std::dec << '\n';
  }
  amrex::Finalize();
}
