#include "DistributedPointLocation.H"
#include "DistributedSurfaceValidation.H"
#include "NonconvexVoxelPartition.H"
#include "StlSurface.H"
#include "SurfaceRouting.H"
#include "SurfaceTriangleIndex.H"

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
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using lbm3d::preprocess::Point3;
using lbm3d::preprocess::Triangle;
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
    if (x_lo >= x_hi || y_lo >= y_hi) {
      continue;
    }
    double const volume = (x_hi - x_lo) * (y_hi - y_lo);
    result.volume += volume;
    result.first[0] += volume * (x_lo + x_hi) / 2.0;
    result.first[1] += volume * (y_lo + y_hi) / 2.0;
    result.first[2] += volume / 2.0;
  }
  return result;
}

bool Close(double a, double b) { return std::abs(a - b) < 1.0e-11; }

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
    SurfaceTriangleIndex const index(surface.Triangles(), boxes, geometry,
                                     owned_boxes);

    struct PendingVoxel {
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
      pending.push_back(
          {voxel, std::move(partition), queries.size(), points.size()});
      queries.insert(queries.end(), points.begin(), points.end());
    }
    auto const states = location.Locate(queries);
    double local_solid_volume = 0.0;
    int local_voxel_count = 0;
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
      ++local_voxel_count;
    }
    double solid_volume = 0.0;
    int voxel_count = 0;
    BL_MPI_REQUIRE(MPI_Allreduce(&local_solid_volume, &solid_volume, 1,
                                 MPI_DOUBLE, MPI_SUM, comm));
    BL_MPI_REQUIRE(MPI_Allreduce(&local_voxel_count, &voxel_count, 1, MPI_INT,
                                 MPI_SUM, comm));
    assert(voxel_count == 16);
    assert(Close(solid_volume, 3.0));
    amrex::Print() << "routed nonconvex voxels=" << voxel_count
                   << " solid_volume=" << solid_volume << '\n';
  }
  amrex::Finalize();
}
