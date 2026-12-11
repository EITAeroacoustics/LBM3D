#include "NonconvexFluidBoxes.H"

#include "DistributedPointLocation.H"
#include "NonconvexVoxelPartition.H"
#include "ParallelGeometry.H"
#include "SurfaceTriangleIndex.H"

#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lbm3d::preprocess {
namespace {

using CellIndex = std::array<int, 3>;

struct CellHash {
  std::size_t operator()(CellIndex const& cell) const noexcept {
    std::uint64_t value = 1469598103934665603ull;
    for (int coordinate : cell) {
      value ^= static_cast<std::uint32_t>(coordinate);
      value *= 1099511628211ull;
    }
    return static_cast<std::size_t>(value);
  }
};

struct ActiveBox {
  int id;
  std::size_t output_position;
  amrex::Box cells;
};

using CandidateBuckets =
    std::unordered_map<CellIndex, std::vector<SurfaceTriangle const*>,
                       CellHash>;

VoxelBox CellVoxel(CellIndex const& cell, amrex::Geometry const& geometry) {
  VoxelBox voxel;
  for (int axis = 0; axis < 3; ++axis) {
    voxel.lower[axis] =
        geometry.ProbLo(axis) + cell[axis] * geometry.CellSize(axis);
    voxel.upper[axis] = voxel.lower[axis] + geometry.CellSize(axis);
  }
  return voxel;
}

amrex::Box SurfaceCellBounds(SurfaceBounds const& bounds,
                             amrex::Geometry const& geometry) {
  amrex::IntVect lower;
  amrex::IntVect upper;
  for (int axis = 0; axis < 3; ++axis) {
    lower[axis] = static_cast<int>(
        std::floor((bounds.lower[axis] - geometry.ProbLo(axis)) /
                   geometry.CellSize(axis)));
    upper[axis] = static_cast<int>(
        std::floor((bounds.upper[axis] - geometry.ProbLo(axis)) /
                   geometry.CellSize(axis)));
  }
  return {lower, upper};
}

CandidateBuckets
BuildBuckets(ActiveBox const& box,
             std::vector<SurfaceTriangle const*> const& box_triangles,
             amrex::Geometry const& geometry) {
  CandidateBuckets buckets;
  for (SurfaceTriangle const* triangle : box_triangles) {
    CellIndex lower{};
    CellIndex upper{};
    for (int axis = 0; axis < 3; ++axis) {
      double minimum = triangle->geometry.vertices[0][axis];
      double maximum = minimum;
      for (Point3 const& vertex : triangle->geometry.vertices) {
        minimum = std::min(minimum, vertex[axis]);
        maximum = std::max(maximum, vertex[axis]);
      }
      lower[axis] = std::max(
          box.cells.smallEnd(axis),
          static_cast<int>(std::floor((minimum - geometry.ProbLo(axis)) /
                                      geometry.CellSize(axis))));
      upper[axis] = std::min(
          box.cells.bigEnd(axis),
          static_cast<int>(std::floor((maximum - geometry.ProbLo(axis)) /
                                      geometry.CellSize(axis))));
    }
    for (int k = lower[2]; k <= upper[2]; ++k) {
      for (int j = lower[1]; j <= upper[1]; ++j) {
        for (int i = lower[0]; i <= upper[0]; ++i) {
          buckets[{i, j, k}].push_back(triangle);
        }
      }
    }
  }
  return buckets;
}

struct PendingCell {
  std::size_t output_position;
  CellIndex cell;
  VoxelBox voxel;
  std::vector<SurfaceTriangle const*> candidates;
  std::unique_ptr<NonconvexVoxelPartition> partition;
  std::vector<Point3> queries;
  std::size_t query_offset = 0;
  VoxelMaterialMoments moments;
};

void Advance(CellIndex& cell, amrex::Box const& box) {
  if (++cell[0] > box.bigEnd(0)) {
    cell[0] = box.smallEnd(0);
    if (++cell[1] > box.bigEnd(1)) {
      cell[1] = box.smallEnd(1);
      ++cell[2];
    }
  }
}

} // namespace

std::vector<SurfelBoxData> BuildNonconvexFluidBoxData(
    amrex::BoxArray const& grid_boxes,
    amrex::DistributionMapping const& mapping, amrex::Geometry const& geometry,
    RoutedSurface const& surface,
    DistributedSolidPointLocation const& point_location,
    amrex::BoxArray const* covered_by_child, unsigned geometry_workers,
    SurfelTolerances const& tolerances) {
  int const rank = amrex::ParallelDescriptor::MyProc();
  amrex::Box const surface_cells =
      SurfaceCellBounds(surface.Bounds(), geometry);
  std::vector<SurfelBoxData> output;
  std::vector<ActiveBox> active;
  std::vector<int> active_ids;
  std::uint64_t local_cell_count = 0;
  for (int box_id = 0; box_id < grid_boxes.size(); ++box_id) {
    if (mapping[box_id] != rank) {
      continue;
    }
    std::size_t const position = output.size();
    output.push_back({box_id, {}, {}, {}});
    amrex::Box const cells = grid_boxes[box_id] & surface_cells;
    if (cells.ok()) {
      std::uint64_t uncovered_cells =
          static_cast<std::uint64_t>(cells.numPts());
      if (covered_by_child != nullptr) {
        uncovered_cells = 0;
        for (int k = cells.smallEnd(2); k <= cells.bigEnd(2); ++k) {
          for (int j = cells.smallEnd(1); j <= cells.bigEnd(1); ++j) {
            for (int i = cells.smallEnd(0); i <= cells.bigEnd(0); ++i) {
              uncovered_cells +=
                  !covered_by_child->contains(amrex::IntVect(i, j, k));
            }
          }
        }
      }
      if (uncovered_cells > 0) {
        active.push_back({box_id, position, cells});
        active_ids.push_back(box_id);
        local_cell_count += uncovered_cells;
      }
    }
  }
  std::uint64_t maximum_cell_count = 0;
  BL_MPI_REQUIRE(MPI_Allreduce(&local_cell_count, &maximum_cell_count, 1,
                               MPI_UINT64_T, MPI_MAX,
                               amrex::ParallelDescriptor::Communicator()));
  SurfaceTriangleIndex const triangle_index(surface.Triangles(), grid_boxes,
                                            geometry, active_ids);
  std::size_t active_position = 0;
  CellIndex next_cell{};
  bool loaded = false;
  CandidateBuckets candidates;
  auto next = [&](PendingCell& pending) {
    while (active_position < active.size()) {
      ActiveBox const& box = active[active_position];
      if (!loaded) {
        candidates = BuildBuckets(box, triangle_index.ForBox(box.id), geometry);
        next_cell = {box.cells.smallEnd(0), box.cells.smallEnd(1),
                     box.cells.smallEnd(2)};
        loaded = true;
      }
      if (next_cell[2] > box.cells.bigEnd(2)) {
        candidates.clear();
        loaded = false;
        ++active_position;
        continue;
      }
      CellIndex const cell = next_cell;
      Advance(next_cell, box.cells);
      if (covered_by_child != nullptr &&
          covered_by_child->contains(
              amrex::IntVect(cell[0], cell[1], cell[2]))) {
        continue;
      }
      pending.output_position = box.output_position;
      pending.cell = cell;
      pending.voxel = CellVoxel(cell, geometry);
      auto const found = candidates.find(cell);
      if (found != candidates.end()) {
        pending.candidates = found->second;
      }
      return true;
    }
    return false;
  };

  constexpr std::size_t batch_cells = 1024;
  std::uint64_t const batches =
      (maximum_cell_count + batch_cells - 1) / batch_cells;
  for (std::uint64_t batch = 0; batch < batches; ++batch) {
    std::vector<PendingCell> pending;
    pending.reserve(batch_cells);
    while (pending.size() < batch_cells) {
      PendingCell cell;
      if (!next(cell)) {
        break;
      }
      pending.push_back(std::move(cell));
    }
    ParallelGeometry(pending.size(), geometry_workers, [&](std::size_t index) {
      PendingCell& cell = pending[index];
      if (cell.candidates.empty()) {
        Point3 point{};
        for (int axis = 0; axis < 3; ++axis) {
          point[axis] = 0.5 * (cell.voxel.lower[axis] + cell.voxel.upper[axis]);
        }
        point[1] = std::nextafter(point[1], cell.voxel.upper[1]);
        point[2] = std::nextafter(point[2], cell.voxel.lower[2]);
        cell.queries.push_back(point);
      } else {
        std::vector<Triangle> triangles;
        triangles.reserve(cell.candidates.size());
        for (SurfaceTriangle const* triangle : cell.candidates) {
          triangles.push_back(triangle->geometry);
        }
        cell.partition = std::make_unique<NonconvexVoxelPartition>(
            triangles, cell.voxel, tolerances);
        cell.queries = cell.partition->QueryPoints();
      }
    });
    std::vector<Point3> queries;
    for (PendingCell& cell : pending) {
      cell.query_offset = queries.size();
      queries.insert(queries.end(), cell.queries.begin(), cell.queries.end());
      std::vector<Point3>().swap(cell.queries);
    }
    std::vector<char> const states = point_location.Locate(queries);
    ParallelGeometry(pending.size(), geometry_workers, [&](std::size_t index) {
      PendingCell& cell = pending[index];
      if (cell.partition) {
        std::vector<char> const cell_states(
            states.begin() + cell.query_offset,
            states.begin() + (index + 1 < pending.size()
                                  ? pending[index + 1].query_offset
                                  : states.size()));
        cell.moments = cell.partition->Evaluate(cell_states);
      } else if (states[cell.query_offset] == 1) {
        cell.moments.solid.volume =
            (cell.voxel.upper[0] - cell.voxel.lower[0]) *
            (cell.voxel.upper[1] - cell.voxel.lower[1]) *
            (cell.voxel.upper[2] - cell.voxel.lower[2]);
        for (int axis = 0; axis < 3; ++axis) {
          cell.moments.solid.centroid[axis] =
              0.5 * (cell.voxel.lower[axis] + cell.voxel.upper[axis]);
        }
      }
    });
    for (PendingCell const& cell : pending) {
      if (cell.moments.solid.volume > 0.0) {
        output[cell.output_position].fluid_cells.push_back(
            {cell.cell, cell.moments.fluid.volume,
             cell.moments.fluid.centroid});
      }
    }
  }
  return output;
}

} // namespace lbm3d::preprocess
