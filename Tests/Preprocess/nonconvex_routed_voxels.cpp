#include "DistributedPointLocation.H"
#include "DistributedSurfaceValidation.H"
#include "FirstHitSupport.H"
#include "NonconvexFluidBoxes.H"
#include "NonconvexTransportFragments.H"
#include "NonconvexVoxelPartition.H"
#include "StlSurface.H"
#include "SurfaceRouting.H"
#include "SurfaceTriangleIndex.H"

#include <D3Q19.H>
#include <ReflectedTransportMerge.H>

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using lbm3d::preprocess::CellIndex;
using lbm3d::preprocess::Point3;
using lbm3d::preprocess::Triangle;
using lbm3d::preprocess::VolumeMoment;
using lbm3d::preprocess::VoxelBox;

struct AnalyticMoment {
  double volume = 0.0;
  Point3 first{};
};

AnalyticMoment LShapeIntersection(VoxelBox const& voxel) {
  AnalyticMoment result;
  for (std::array<int, 2> const cell :
       {std::array<int, 2>{0, 0}, {1, 0}, {0, 1}}) {
    double const x_lo = std::max(voxel.lower[0], double(cell[0]));
    double const x_hi = std::min(voxel.upper[0], double(cell[0] + 1));
    double const y_lo = std::max(voxel.lower[1], double(cell[1]));
    double const y_hi = std::min(voxel.upper[1], double(cell[1] + 1));
    double const z_lo = std::max(voxel.lower[2], 0.0);
    double const z_hi = std::min(voxel.upper[2], 1.0);
    if (x_lo >= x_hi || y_lo >= y_hi || z_lo >= z_hi) {
      continue;
    }
    double const volume = (x_hi - x_lo) * (y_hi - y_lo) * (z_hi - z_lo);
    result.volume += volume;
    result.first[0] += volume * (x_lo + x_hi) / 2.0;
    result.first[1] += volume * (y_lo + y_hi) / 2.0;
    result.first[2] += volume * (z_lo + z_hi) / 2.0;
  }
  return result;
}

bool Close(double a, double b) { return std::abs(a - b) < 1.0e-11; }

void Mix(std::uint64_t& signature, std::uint64_t bits) {
  signature ^= bits;
  signature *= 1099511628211ull;
}

void MixDouble(std::uint64_t& signature, double value) {
  std::uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  Mix(signature, bits);
}

} // namespace

int main(int argc, char* argv[]) {
  if (argc != 2) {
    throw std::invalid_argument("Pass the binary L-shaped STL fixture path.");
  }
  int amrex_argc = 1;
  amrex::Initialize(amrex_argc, argv);
  {
    using namespace lbm3d::preprocess;
    MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();
    auto shard = ReadBinaryStlShard(argv[1], comm);
    assert(shard.triangle_count == 28);
    SurfaceBounds const bounds = GlobalSurfaceBounds(shard.triangles);
    DistributedSolidPointLocation const location(shard, bounds);
    amrex::Box const domain(amrex::IntVect(0, 0, 0), amrex::IntVect(5, 5, 4));
    amrex::RealBox const physical({-1.5, -1.5, -2.0}, {4.5, 4.5, 3.0});
    amrex::Array<int, 3> const periodic{0, 0, 0};
    amrex::Geometry const geometry(domain, physical, 0, periodic);
    amrex::BoxArray boxes(domain);
    boxes.maxSize(1);
    amrex::DistributionMapping const mapping(boxes);
    int const rank = amrex::ParallelDescriptor::MyProc();
    std::vector<int> owned_boxes;
    for (int box_id = 0; box_id < boxes.size(); ++box_id) {
      amrex::Box const& box = boxes[box_id];
      if (mapping[box_id] == rank && box.smallEnd(0) >= 1 &&
          box.smallEnd(0) <= 4 && box.smallEnd(1) >= 1 &&
          box.smallEnd(1) <= 4 && box.smallEnd(2) == 2) {
        owned_boxes.push_back(box_id);
      }
    }
    auto const surface = BuildRoutedClosedSurface(
        std::move(shard), {{&boxes, &mapping, &geometry}});
    assert((surface.Bounds().lower == Point3{0.0, 0.0, 0.0}));
    assert((surface.Bounds().upper == Point3{2.0, 2.0, 1.0}));
    auto const fluid_boxes = BuildNonconvexFluidBoxData(
        boxes, mapping, geometry, surface, location, nullptr, 1);
    double local_box_solid_volume = 0.0;
    for (auto const& box_data : fluid_boxes) {
      for (auto const& cell : box_data.fluid_cells) {
        VoxelBox const voxel{
            {geometry.ProbLo(0) + cell.cell[0] * geometry.CellSize(0),
             geometry.ProbLo(1) + cell.cell[1] * geometry.CellSize(1),
             geometry.ProbLo(2) + cell.cell[2] * geometry.CellSize(2)},
            {geometry.ProbLo(0) + (cell.cell[0] + 1) * geometry.CellSize(0),
             geometry.ProbLo(1) + (cell.cell[1] + 1) * geometry.CellSize(1),
             geometry.ProbLo(2) + (cell.cell[2] + 1) * geometry.CellSize(2)}};
        AnalyticMoment const expected = LShapeIntersection(voxel);
        assert(Close(cell.volume, 1.0 - expected.volume));
        if (cell.volume > 0.0) {
          for (int axis = 0; axis < 3; ++axis) {
            double const full_first =
                0.5 * (voxel.lower[axis] + voxel.upper[axis]);
            assert(Close(cell.volume * cell.centroid[axis],
                         full_first - expected.first[axis]));
          }
        }
        local_box_solid_volume += 1.0 - cell.volume;
      }
    }
    double box_solid_volume = 0.0;
    BL_MPI_REQUIRE(MPI_Allreduce(&local_box_solid_volume, &box_solid_volume, 1,
                                 MPI_DOUBLE, MPI_SUM, comm));
    assert(Close(box_solid_volume, 3.0));
    SurfaceTriangleIndex const index(surface.Triangles(), boxes, geometry,
                                     owned_boxes);

    struct PendingVoxel {
      std::array<int, 3> cell;
      VoxelBox voxel;
      std::unique_ptr<NonconvexVoxelPartition> partition;
      std::size_t query_offset;
      std::size_t query_count;
    };
    std::vector<PendingVoxel> pending;
    std::vector<Point3> queries;
    for (int box_id : owned_boxes) {
      auto const& box = boxes[box_id];
      VoxelBox const voxel{
          {geometry.ProbLo(0) + box.smallEnd(0) * geometry.CellSize(0),
           geometry.ProbLo(1) + box.smallEnd(1) * geometry.CellSize(1), 0.0},
          {geometry.ProbLo(0) + (box.bigEnd(0) + 1) * geometry.CellSize(0),
           geometry.ProbLo(1) + (box.bigEnd(1) + 1) * geometry.CellSize(1),
           1.0}};
      std::vector<Triangle> candidates;
      for (SurfaceTriangle const* triangle : index.ForBox(box_id)) {
        candidates.push_back(triangle->geometry);
      }
      auto partition =
          std::make_unique<NonconvexVoxelPartition>(candidates, voxel);
      auto points = partition->QueryPoints();
      pending.push_back({{box.smallEnd(0), box.smallEnd(1), box.smallEnd(2)},
                         voxel,
                         std::move(partition),
                         queries.size(),
                         points.size()});
      queries.insert(queries.end(), points.begin(), points.end());
    }
    auto const states = location.Locate(queries);
    double local_solid_volume = 0.0;
    double local_first_hit_volume = 0.0;
    std::array<double, lbm3d::d3q19::ndir> local_direction_support{};
    std::array<double, 16 * lbm3d::d3q19::ndir> local_cell_support{};
    std::uint64_t local_plan_signature = 0;
    int local_first_hit_sources = 0;
    int local_voxel_count = 0;
    auto const fluid_at = [&](CellIndex const& cell) {
      VoxelBox const voxel{
          {geometry.ProbLo(0) + cell[0] * geometry.CellSize(0),
           geometry.ProbLo(1) + cell[1] * geometry.CellSize(1),
           geometry.ProbLo(2) + cell[2] * geometry.CellSize(2)},
          {geometry.ProbLo(0) + (cell[0] + 1) * geometry.CellSize(0),
           geometry.ProbLo(1) + (cell[1] + 1) * geometry.CellSize(1),
           geometry.ProbLo(2) + (cell[2] + 1) * geometry.CellSize(2)}};
      AnalyticMoment const solid = LShapeIntersection(voxel);
      VolumeMoment fluid;
      fluid.volume = 1.0 - solid.volume;
      if (fluid.volume > 0.0) {
        for (int axis = 0; axis < 3; ++axis) {
          fluid.centroid[axis] =
              (0.5 * (voxel.lower[axis] + voxel.upper[axis]) -
               solid.first[axis]) /
              fluid.volume;
        }
      }
      return fluid;
    };
    auto const valid_cell = [&](CellIndex const& cell) {
      return geometry.Domain().contains(
          amrex::IntVect(cell[0], cell[1], cell[2]));
    };
    for (PendingVoxel const& item : pending) {
      std::vector<char> const cell_states(states.begin() + item.query_offset,
                                          states.begin() + item.query_offset +
                                              item.query_count);
      auto const moments = item.partition->Evaluate(cell_states);
      AnalyticMoment const expected = LShapeIntersection(item.voxel);
      assert(Close(moments.solid.volume, expected.volume));
      assert(Close(moments.fluid.volume, 1.0 - expected.volume));
      for (int axis = 0; axis < 3; ++axis) {
        double const full_first =
            (item.voxel.lower[axis] + item.voxel.upper[axis]) / 2.0;
        assert(Close(moments.solid.volume * moments.solid.centroid[axis],
                     expected.first[axis]));
        assert(Close(moments.fluid.volume * moments.fluid.centroid[axis],
                     full_first - expected.first[axis]));
      }
      local_solid_volume += moments.solid.volume;
      auto const fluid_pieces = item.partition->FluidSubcells(cell_states);
      CellRegion const neighborhood{
          {item.cell[0] - 1, item.cell[1] - 1, item.cell[2] - 1},
          {item.cell[0] + 1, item.cell[1] + 1, item.cell[2] + 1},
          {geometry.ProbLo(0), geometry.ProbLo(1), geometry.ProbLo(2)},
          {geometry.CellSize(0), geometry.CellSize(1), geometry.CellSize(2)}};
      auto const surfels = BuildLocalSurfels(surface.Triangles(), neighborhood);
      std::vector<SurfelRecord const*> nearby;
      for (SurfelRecord const& surfel : surfels) {
        nearby.push_back(&surfel);
      }
      for (int q = 1; q < lbm3d::d3q19::ndir; ++q) {
        std::array<int, 3> const direction{
            lbm3d::d3q19::cx[q], lbm3d::d3q19::cy[q], lbm3d::d3q19::cz[q]};
        Point3 const displacement{direction[0] * neighborhood.cell_size[0],
                                  direction[1] * neighborhood.cell_size[1],
                                  direction[2] * neighborhood.cell_size[2]};
        double source_support = 0.0;
        for (SurfelRecord const& surfel : surfels) {
          double approach = 0.0;
          for (int axis = 0; axis < 3; ++axis) {
            approach += surfel.geometry.normal[axis] * displacement[axis];
          }
          if (approach >= 0.0) {
            continue;
          }
          auto const pieces = BuildFirstHitSupportPieces(
              surfel, nearby, displacement, item.voxel, fluid_pieces);
          auto const support = FirstHitSupportMoments(pieces, item.voxel);
          source_support += support.volume;
          double routed_volume = 0.0;
          Point3 routed_first{};
          for (auto const& route : BuildFirstHitTargetRoutes(
                   pieces, surfel, item.cell, direction,
                   neighborhood.domain_lower, neighborhood.cell_size)) {
            routed_volume += route.moments.volume;
            for (int axis = 0; axis < 3; ++axis) {
              routed_first[axis] += route.moments.first_moment[axis];
            }
          }
          assert(Close(routed_volume, support.volume));
          for (int axis = 0; axis < 3; ++axis) {
            assert(Close(routed_first[axis], support.first_moment[axis]));
          }
        }
        assert(source_support <= moments.fluid.volume + 1.0e-11);
        local_direction_support[q] += source_support;
        int const local_x = item.cell[0] - 1;
        int const local_y = item.cell[1] - 1;
        local_cell_support[(local_y * 4 + local_x) * lbm3d::d3q19::ndir + q] =
            source_support;
      }
      auto const fragments = BuildNonconvexSourceFragments(
          0, item.cell, neighborhood.domain_lower, neighborhood.cell_size,
          moments.fluid, fluid_pieces, surfels, fluid_at, valid_cell);
      auto const merged = lbm3d::case_io::MergeTransportSourceFragments(
          fragments, neighborhood.cell_size,
          [&](CellIndex const& cell) { return fluid_at(cell).volume == 0.0; });
      std::uint64_t plan_hash = 1469598103934665603ull;
      for (int coordinate : item.cell) {
        Mix(plan_hash, static_cast<std::uint32_t>(coordinate));
      }
      for (auto const& source : merged) {
        Mix(plan_hash, source.incoming_direction);
        MixDouble(plan_hash, source.fluid.volume);
        MixDouble(plan_hash, source.hit.volume);
        for (int axis = 0; axis < 3; ++axis) {
          MixDouble(plan_hash, source.fluid.first_moment[axis]);
          MixDouble(plan_hash, source.hit.first_moment[axis]);
        }
        for (double second : source.hit_second_moment) {
          MixDouble(plan_hash, second);
        }
        Mix(plan_hash, source.targets.size());
        for (auto const& target : source.targets) {
          for (int coordinate : target.target_cell) {
            Mix(plan_hash, static_cast<std::uint32_t>(coordinate));
          }
          Mix(plan_hash, target.outgoing_direction);
          MixDouble(plan_hash, target.moment.volume);
          for (double first : target.moment.first_moment) {
            MixDouble(plan_hash, first);
          }
        }
      }
      local_plan_signature ^= plan_hash;
      if (Close(item.voxel.lower[0], 0.5) && Close(item.voxel.lower[1], 0.5)) {
        assert(!merged.empty());
        auto const q9 =
            std::find_if(merged.begin(), merged.end(), [](auto const& source) {
              return source.incoming_direction == 9;
            });
        assert(q9 != merged.end());
        assert(Close(q9->fluid.volume, 0.25));
        assert(Close(q9->hit.volume, 0.25));
        double q9_target_volume = 0.0;
        for (auto const& target : q9->targets) {
          q9_target_volume += target.moment.volume;
        }
        assert(Close(q9_target_volume, q9->fluid.volume));
        double source_support = 0.0;
        double target_support = 0.0;
        for (SurfelRecord const& surfel : surfels) {
          if (surfel.geometry.normal != Point3{0.0, 1.0, 0.0}) {
            continue;
          }
          auto const pieces = BuildFirstHitSupportPieces(
              surfel, nearby, {1.0, -1.0, 0.0}, item.voxel, fluid_pieces);
          source_support += FirstHitSupportMoments(pieces, item.voxel).volume;
          for (auto const& route : BuildFirstHitTargetRoutes(
                   pieces, surfel, item.cell, {1, -1, 0},
                   neighborhood.domain_lower, neighborhood.cell_size)) {
            target_support += route.moments.volume;
          }
        }
        assert(Close(source_support, 0.25));
        assert(Close(target_support, source_support));
        local_first_hit_volume = source_support;
        ++local_first_hit_sources;
      }
      ++local_voxel_count;
    }
    double solid_volume = 0.0;
    double first_hit_volume = 0.0;
    std::array<double, lbm3d::d3q19::ndir> direction_support{};
    std::array<double, 16 * lbm3d::d3q19::ndir> cell_support{};
    std::uint64_t plan_signature = 0;
    int voxel_count = 0;
    int first_hit_sources = 0;
    BL_MPI_REQUIRE(MPI_Allreduce(&local_solid_volume, &solid_volume, 1,
                                 MPI_DOUBLE, MPI_SUM, comm));
    BL_MPI_REQUIRE(MPI_Allreduce(&local_voxel_count, &voxel_count, 1, MPI_INT,
                                 MPI_SUM, comm));
    BL_MPI_REQUIRE(MPI_Allreduce(&local_first_hit_volume, &first_hit_volume, 1,
                                 MPI_DOUBLE, MPI_SUM, comm));
    BL_MPI_REQUIRE(MPI_Allreduce(local_direction_support.data(),
                                 direction_support.data(), lbm3d::d3q19::ndir,
                                 MPI_DOUBLE, MPI_SUM, comm));
    BL_MPI_REQUIRE(MPI_Allreduce(local_cell_support.data(), cell_support.data(),
                                 static_cast<int>(cell_support.size()),
                                 MPI_DOUBLE, MPI_SUM, comm));
    BL_MPI_REQUIRE(MPI_Allreduce(&local_first_hit_sources, &first_hit_sources,
                                 1, MPI_INT, MPI_SUM, comm));
    BL_MPI_REQUIRE(MPI_Allreduce(&local_plan_signature, &plan_signature, 1,
                                 MPI_UINT64_T, MPI_BXOR, comm));
    assert(voxel_count == 16);
    assert(first_hit_sources == 1);
    assert(Close(first_hit_volume, 0.25));
    assert(Close(solid_volume, 3.0));
    // Each cell has one owner, so MPI only adds exact zeros to its values.
    std::uint64_t signature = 1469598103934665603ull;
    for (double const volume : cell_support) {
      MixDouble(signature, volume);
    }
    amrex::Print() << "routed nonconvex voxels=" << voxel_count
                   << " solid_volume=" << solid_volume
                   << " q9_support=" << direction_support[9]
                   << " support_signature=" << signature
                   << " plan_signature=" << plan_signature << '\n';

    // The refined grid spans more than one bounded point-location batch.
    auto fine_shard = ReadBinaryStlShard(argv[1], comm);
    amrex::Box const fine_domain(amrex::IntVect(0, 0, 0),
                                 amrex::IntVect(31, 31, 23));
    amrex::RealBox const fine_physical({-1.0, -1.0, -1.0}, {3.0, 3.0, 2.0});
    amrex::Geometry const fine_geometry(fine_domain, fine_physical, 0,
                                        periodic);
    amrex::BoxArray fine_boxes(fine_domain);
    fine_boxes.maxSize(8);
    amrex::DistributionMapping const fine_mapping(fine_boxes);
    DistributedSolidPointLocation const fine_location(fine_shard, bounds);
    auto const fine_surface = BuildRoutedClosedSurface(
        std::move(fine_shard), {{&fine_boxes, &fine_mapping, &fine_geometry}});
    auto const fine_fluid_boxes =
        BuildNonconvexFluidBoxData(fine_boxes, fine_mapping, fine_geometry,
                                   fine_surface, fine_location, nullptr, 1);
    auto const fine_parallel_boxes =
        BuildNonconvexFluidBoxData(fine_boxes, fine_mapping, fine_geometry,
                                   fine_surface, fine_location, nullptr, 2);
    assert(fine_parallel_boxes.size() == fine_fluid_boxes.size());
    for (std::size_t box = 0; box < fine_fluid_boxes.size(); ++box) {
      auto const& serial = fine_fluid_boxes[box];
      auto const& parallel = fine_parallel_boxes[box];
      assert(serial.box_id == parallel.box_id);
      assert(serial.fluid_cells.size() == parallel.fluid_cells.size());
      for (std::size_t cell = 0; cell < serial.fluid_cells.size(); ++cell) {
        assert(serial.fluid_cells[cell].cell ==
               parallel.fluid_cells[cell].cell);
        assert(serial.fluid_cells[cell].volume ==
               parallel.fluid_cells[cell].volume);
        assert(serial.fluid_cells[cell].centroid ==
               parallel.fluid_cells[cell].centroid);
      }
    }
    double local_fine_solid_volume = 0.0;
    for (auto const& box_data : fine_fluid_boxes) {
      for (auto const& cell : box_data.fluid_cells) {
        VoxelBox fine_voxel;
        for (int axis = 0; axis < 3; ++axis) {
          fine_voxel.lower[axis] =
              fine_geometry.ProbLo(axis) +
              cell.cell[axis] * fine_geometry.CellSize(axis);
          fine_voxel.upper[axis] =
              fine_voxel.lower[axis] + fine_geometry.CellSize(axis);
        }
        AnalyticMoment const expected = LShapeIntersection(fine_voxel);
        double const cell_volume = 0.125 * 0.125 * 0.125;
        assert(Close(cell.volume, cell_volume - expected.volume));
        if (cell.volume > 0.0) {
          for (int axis = 0; axis < 3; ++axis) {
            double const full_first =
                cell_volume *
                (fine_voxel.lower[axis] + fine_voxel.upper[axis]) / 2.0;
            assert(Close(cell.volume * cell.centroid[axis],
                         full_first - expected.first[axis]));
          }
        }
        local_fine_solid_volume += cell_volume - cell.volume;
      }
    }
    double fine_solid_volume = 0.0;
    BL_MPI_REQUIRE(MPI_Allreduce(&local_fine_solid_volume, &fine_solid_volume,
                                 1, MPI_DOUBLE, MPI_SUM, comm));
    assert(Close(fine_solid_volume, 3.0));

    amrex::BoxArray covered_by_child(
        amrex::Box(amrex::IntVect(8, 8, 8), amrex::IntVect(15, 15, 15)));
    auto const uncovered_fluid_boxes = BuildNonconvexFluidBoxData(
        fine_boxes, fine_mapping, fine_geometry, fine_surface, fine_location,
        &covered_by_child, 1);
    double local_uncovered_solid_volume = 0.0;
    for (auto const& box_data : uncovered_fluid_boxes) {
      for (auto const& cell : box_data.fluid_cells) {
        assert(!covered_by_child.contains(
            amrex::IntVect(cell.cell[0], cell.cell[1], cell.cell[2])));
        local_uncovered_solid_volume += 0.125 * 0.125 * 0.125 - cell.volume;
      }
    }
    double uncovered_solid_volume = 0.0;
    BL_MPI_REQUIRE(MPI_Allreduce(&local_uncovered_solid_volume,
                                 &uncovered_solid_volume, 1, MPI_DOUBLE,
                                 MPI_SUM, comm));
    assert(Close(uncovered_solid_volume, 2.0));
  }
  amrex::Finalize();
}
