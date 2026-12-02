#include <CasePackage.H>
#include <SurfelPackage.H>
#include <SurfelGather.H>
#include <SurfelRoutes.H>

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
#include <set>
#include <string>
#include <utility>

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
  long long fluid_cells = 0;
  long long directions = 0;
  long long supports = 0;
  std::uint64_t hash = 0;
  double solid_volume = 0.0;
  double surface_volume = 0.0;
};

Summary Summarize(std::vector<lbm3d::SurfelBoxData> const& local,
                  double cell_volume, std::array<double, 3> const& center) {
  Summary result;
  result.boxes = local.size();
  for (auto const& box : local) {
    std::set<std::pair<std::uint64_t, std::array<int, 3>>> seen_surfels;
    result.fluid_cells += box.fluid_cells.size();
    for (auto const& fluid : box.fluid_cells) {
      assert(std::isfinite(fluid.volume) && fluid.volume >= 0.0 &&
             fluid.volume <= cell_volume);
      result.solid_volume += cell_volume - fluid.volume;
      std::uint64_t hash = Mix(14695981039346656037ULL, box.box_id);
      for (int cell : fluid.cell) {
        hash = Mix(hash, static_cast<std::uint64_t>(cell));
      }
      hash = Mix(hash, Bits(fluid.volume));
      for (double value : fluid.centroid) {
        hash = Mix(hash, Bits(value));
      }
      result.hash ^= hash;
    }
    result.directions += box.directions.size();
    for (auto const& direction : box.directions) {
      assert(direction.incoming_direction > 0 &&
             direction.incoming_direction < 19);
      assert(std::isfinite(direction.area) && direction.area > 0.0);
      if (seen_surfels.insert({direction.triangle_id, direction.surfel_cell})
              .second) {
        double projected_centroid = 0.0;
        for (int d = 0; d < 3; ++d) {
          projected_centroid +=
              direction.normal[d] * (direction.centroid[d] - center[d]);
        }
        result.surface_volume += direction.area * projected_centroid / 3.0;
      }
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
  long long local_counts[4]{result.boxes, result.fluid_cells, result.directions,
                            result.supports};
  long long global_counts[4]{};
  MPI_Allreduce(local_counts, global_counts, 4, MPI_LONG_LONG, MPI_SUM,
                amrex::ParallelDescriptor::Communicator());
  MPI_Allreduce(&result.hash, &global.hash, 1, MPI_UINT64_T, MPI_BXOR,
                amrex::ParallelDescriptor::Communicator());
  double local_volumes[2]{result.solid_volume, result.surface_volume};
  double global_volumes[2]{};
  MPI_Allreduce(local_volumes, global_volumes, 2, MPI_DOUBLE, MPI_SUM,
                amrex::ParallelDescriptor::Communicator());
  global.boxes = global_counts[0];
  global.fluid_cells = global_counts[1];
  global.directions = global_counts[2];
  global.supports = global_counts[3];
  global.solid_volume = global_volumes[0];
  global.surface_volume = global_volumes[1];
  return global;
}

long long CheckRoutes(std::vector<lbm3d::SurfelBoxData> const& local,
                      amrex::BoxArray const& boxes,
                      amrex::DistributionMapping const& mapping) {
  auto const plan = lbm3d::ibm::BuildSurfelGatherPlan(local, boxes, mapping);
  auto const& routes = plan.routes;
  long long support_count = 0;
  for (auto const& box : local) {
    for (auto const& direction : box.directions) {
      support_count += direction.supports.size();
    }
  }
  assert(routes.size() == support_count);
  long long remote_supports = 0;
  for (auto const& route : routes) {
    auto const& support = local[route.local_box_index]
                              .directions[route.direction_index]
                              .supports[route.support_index];
    auto const& cell = support.source_cell;
    amrex::IntVect const index(AMREX_D_DECL(cell[0], cell[1], cell[2]));
    assert(boxes[route.source_box_id].contains(index));
    assert(route.source_rank == mapping[route.source_box_id]);
    remote_supports += route.source_rank != amrex::ParallelDescriptor::MyProc();
  }
  AMREX_ALWAYS_ASSERT(plan.outgoing_route_indices.size() <= remote_supports);
  auto const samples = lbm3d::ibm::GatherSurfelSamples(
      plan, [&](std::array<int, 3> const& cell, int direction) {
        amrex::IntVect const index(AMREX_D_DECL(cell[0], cell[1], cell[2]));
        auto const intersections =
            boxes.intersections(amrex::Box(index, index));
        AMREX_ALWAYS_ASSERT(intersections.size() == 1);
        AMREX_ALWAYS_ASSERT(mapping[intersections.front().first] ==
                            amrex::ParallelDescriptor::MyProc());
        double const value =
            1000000.0 * cell[0] + 1000.0 * cell[1] + cell[2] + 0.01 * direction;
        return lbm3d::ibm::SurfelSample{
            value, value + 1.0, {value + 2.0, value + 3.0, value + 4.0}};
      });
  AMREX_ALWAYS_ASSERT(samples.size() == routes.size());
  for (int route = 0; route < routes.size(); ++route) {
    auto const& request = plan.route_requests[route];
    auto const& cell = request.source_cell;
    double const value = 1000000.0 * cell[0] + 1000.0 * cell[1] + cell[2] +
                         0.01 * request.incoming_direction;
    AMREX_ALWAYS_ASSERT(samples[route].post_collision_population == value);
    AMREX_ALWAYS_ASSERT(samples[route].rho == value + 1.0);
    for (int component = 0; component < 3; ++component) {
      AMREX_ALWAYS_ASSERT(samples[route].velocity[component] ==
                          value + 2.0 + component);
    }
  }
  long long global_remote = 0;
  MPI_Allreduce(&remote_supports, &global_remote, 1, MPI_LONG_LONG, MPI_SUM,
                amrex::ParallelDescriptor::Communicator());
  return global_remote;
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
    auto const geometry = lbm3d::CaseGeometry(package);
    double cell_volume = 1.0;
    std::array<double, 3> center{};
    for (int d = 0; d < 3; ++d) {
      cell_volume *= geometry.CellSize(d);
      center[d] = 0.5 * (geometry.ProbLo(d) + geometry.ProbHi(d));
    }
    auto const original_boxes =
        lbm3d::ReadSurfelBoxes(directory, package.boxes, mapping);
    auto const original = Summarize(original_boxes, cell_volume, center);
    long long const original_remote =
        CheckRoutes(original_boxes, package.boxes, mapping);
    amrex::Vector<int> owners = mapping.ProcessorMap();
    for (int box = 0; box < owners.size(); ++box) {
      owners[box] = (box + 1) % amrex::ParallelDescriptor::NProcs();
    }
    amrex::DistributionMapping const alternate(owners);
    auto const remapped_boxes =
        lbm3d::ReadSurfelBoxes(directory, package.boxes, alternate);
    auto const remapped = Summarize(remapped_boxes, cell_volume, center);
    long long const remapped_remote =
        CheckRoutes(remapped_boxes, package.boxes, alternate);
    assert(original.boxes == package.boxes.size());
    assert(original.fluid_cells > 0 && original.directions > 0 &&
           original.supports > 0);
    assert(original.boxes == remapped.boxes);
    assert(original.fluid_cells == remapped.fluid_cells);
    assert(original.directions == remapped.directions);
    assert(original.supports == remapped.supports);
    assert(original.hash == remapped.hash);
    assert(std::abs(original.solid_volume - original.surface_volume) < 1.0e-10);
    assert(std::abs(original.solid_volume - remapped.solid_volume) < 1.0e-10);
    if (amrex::ParallelDescriptor::NProcs() > 1) {
      assert(remapped_remote > 0);
    }
    amrex::Print() << "SURFEL_PACKAGE ranks="
                   << amrex::ParallelDescriptor::NProcs()
                   << " boxes=" << original.boxes
                   << " fluid_cells=" << original.fluid_cells
                   << " directions=" << original.directions
                   << " supports=" << original.supports << " hash=" << std::hex
                   << original.hash << std::dec
                   << " solid_volume=" << std::setprecision(17)
                   << original.solid_volume
                   << " remote_supports=" << original_remote
                   << " remapped_remote_supports=" << remapped_remote << '\n';
  }
  amrex::Finalize();
}
