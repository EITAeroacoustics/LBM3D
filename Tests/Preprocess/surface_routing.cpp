#include <DistributedSurfaceValidation.H>
#include <SurfaceRouting.H>
#include <SurfelGeneration.H>
#include <SurfaceTriangleIndex.H>
#include <SurfelGeometry.H>
#include <SurfelFluidCells.H>

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    using namespace lbm3d::preprocess;
    amrex::Box const domain(amrex::IntVect(0, 0, 0), amrex::IntVect(7, 7, 7));
    amrex::RealBox const bounds({0.0, 0.0, 0.0}, {8.0, 8.0, 8.0});
    amrex::Array<int, 3> const periodic{0, 0, 0};
    amrex::Geometry const geometry(domain, bounds, 0, periodic);
    amrex::BoxArray boxes(domain);
    boxes.maxSize(2);
    amrex::DistributionMapping const mapping(boxes);
    std::vector<SurfaceTriangle> const all{
        {0, Triangle{{Point3{0.5, 0.2, 0.2}, Point3{0.5, 1.2, 0.2},
                      Point3{0.5, 0.2, 1.2}}}},
        {1, Triangle{{Point3{1.5, 0.2, 0.2}, Point3{2.5, 1.2, 0.2},
                      Point3{2.5, 0.2, 1.2}}}},
        {2, Triangle{{Point3{4.5, 0.2, 0.2}, Point3{4.5, 1.2, 0.2},
                      Point3{4.5, 0.2, 1.2}}}},
        {3, Triangle{{Point3{7.5, 0.2, 0.2}, Point3{7.5, 1.2, 0.2},
                      Point3{7.5, 0.2, 1.2}}}}};
    int const rank = amrex::ParallelDescriptor::MyProc();
    int const ranks = amrex::ParallelDescriptor::NProcs();
    std::vector<SurfaceTriangle> shard;
    std::vector<int> owned_boxes;
    for (SurfaceTriangle const& triangle : all) {
      if (triangle.id % ranks == static_cast<std::uint64_t>(rank)) {
        shard.push_back(triangle);
      }
    }
    for (int box_id = 0; box_id < boxes.size(); ++box_id) {
      if (mapping[box_id] == rank) {
        owned_boxes.push_back(box_id);
      }
    }
    auto const routed =
        RouteSurfaceTriangles(shard, {{&boxes, &mapping, &geometry}}, 0);
    SurfaceTriangleIndex const reference(all, boxes, geometry, owned_boxes);
    std::vector<std::uint64_t> expected_ids;
    for (int box_id : owned_boxes) {
      for (SurfaceTriangle const* triangle : reference.ForBox(box_id)) {
        expected_ids.push_back(triangle->id);
      }
    }
    std::sort(expected_ids.begin(), expected_ids.end());
    expected_ids.erase(std::unique(expected_ids.begin(), expected_ids.end()),
                       expected_ids.end());
    assert(routed.size() == expected_ids.size());
    for (std::size_t index = 0; index < routed.size(); ++index) {
      assert(routed[index].id == expected_ids[index]);
      assert(routed[index].geometry.vertices ==
             all[expected_ids[index]].geometry.vertices);
    }

    amrex::BoxArray const covered_first_box(boxes[0]);
    std::vector<int> uncovered_owned_boxes;
    for (int box_id : owned_boxes) {
      if (box_id != 0) {
        uncovered_owned_boxes.push_back(box_id);
      }
    }
    SurfaceTriangleIndex const uncovered_reference(all, boxes, geometry,
                                                   uncovered_owned_boxes);
    std::vector<std::uint64_t> uncovered_ids;
    for (int box_id : uncovered_owned_boxes) {
      for (SurfaceTriangle const* triangle :
           uncovered_reference.ForBox(box_id)) {
        uncovered_ids.push_back(triangle->id);
      }
    }
    std::sort(uncovered_ids.begin(), uncovered_ids.end());
    uncovered_ids.erase(std::unique(uncovered_ids.begin(), uncovered_ids.end()),
                        uncovered_ids.end());
    auto const routed_uncovered = RouteSurfaceTriangles(
        shard, {{&boxes, &mapping, &geometry, &covered_first_box}}, 0);
    assert(routed_uncovered.size() == uncovered_ids.size());
    for (std::size_t index = 0; index < routed_uncovered.size(); ++index) {
      assert(routed_uncovered[index].id == uncovered_ids[index]);
    }

    amrex::Box const fine_domain = amrex::refine(domain, 2);
    amrex::Geometry const fine_geometry(fine_domain, bounds, 0, periodic);
    amrex::BoxArray fine_boxes(fine_domain);
    fine_boxes.maxSize(4);
    amrex::DistributionMapping const fine_mapping(fine_boxes);
    std::vector<int> fine_owned_boxes;
    for (int box_id = 0; box_id < fine_boxes.size(); ++box_id) {
      if (fine_mapping[box_id] == rank) {
        fine_owned_boxes.push_back(box_id);
      }
    }
    SurfaceTriangleIndex const fine_reference(all, fine_boxes, fine_geometry,
                                              fine_owned_boxes);
    for (int box_id : fine_owned_boxes) {
      for (SurfaceTriangle const* triangle : fine_reference.ForBox(box_id)) {
        expected_ids.push_back(triangle->id);
      }
    }
    std::sort(expected_ids.begin(), expected_ids.end());
    expected_ids.erase(std::unique(expected_ids.begin(), expected_ids.end()),
                       expected_ids.end());
    auto const multilevel =
        RouteSurfaceTriangles(shard,
                              {{&boxes, &mapping, &geometry},
                               {&fine_boxes, &fine_mapping, &fine_geometry}},
                              0);
    assert(multilevel.size() == expected_ids.size());
    for (std::size_t index = 0; index < multilevel.size(); ++index) {
      assert(multilevel[index].id == expected_ids[index]);
    }

    Point3 const a{2.0, 2.0, 2.0};
    Point3 const b{4.0, 2.0, 2.0};
    Point3 const c{2.0, 4.0, 2.0};
    Point3 const d{2.0, 2.0, 4.0};
    std::vector<SurfaceTriangle> const tetrahedron{{0, Triangle{{a, c, b}}},
                                                   {1, Triangle{{a, b, d}}},
                                                   {2, Triangle{{a, d, c}}},
                                                   {3, Triangle{{b, c, d}}}};
    std::vector<SurfaceTriangle> tetrahedron_shard;
    for (SurfaceTriangle const& triangle : tetrahedron) {
      if (triangle.id % ranks == static_cast<std::uint64_t>(rank)) {
        tetrahedron_shard.push_back(triangle);
      }
    }
    SurfaceBounds const surface_bounds = GlobalSurfaceBounds(tetrahedron_shard);
    assert(surface_bounds.lower == a);
    assert(surface_bounds.upper == (Point3{4.0, 4.0, 4.0}));
    amrex::BoxArray const full_cover(
        amrex::Box(amrex::IntVect(1, 1, 1), amrex::IntVect(5, 5, 5)));
    amrex::BoxArray const partial_cover(
        amrex::Box(amrex::IntVect(1, 1, 1), amrex::IntVect(3, 5, 5)));
    assert(SurfaceCoveredByChild(surface_bounds, geometry, full_cover));
    assert(!SurfaceCoveredByChild(surface_bounds, geometry, partial_cover));
    auto const planes = RouteInfluentialPlanes(
        tetrahedron_shard, {{&boxes, &mapping, &geometry}}, surface_bounds);
    auto const mixed_level_planes =
        RouteInfluentialPlanes(tetrahedron_shard,
                               {{&boxes, &mapping, &geometry, &full_cover},
                                {&fine_boxes, &fine_mapping, &fine_geometry}},
                               surface_bounds);
    for (int box_id : fine_owned_boxes) {
      amrex::Box const& box = fine_boxes[box_id];
      for (int k = box.smallEnd(2); k <= box.bigEnd(2); ++k) {
        for (int j = box.smallEnd(1); j <= box.bigEnd(1); ++j) {
          for (int i = box.smallEnd(0); i <= box.bigEnd(0); ++i) {
            VoxelBox const voxel{{0.5 * i, 0.5 * j, 0.5 * k},
                                 {0.5 * (i + 1), 0.5 * (j + 1), 0.5 * (k + 1)}};
            auto const full = ConvexFluidVoxelMoment(tetrahedron, voxel);
            auto const distributed =
                ConvexFluidVoxelMoment(mixed_level_planes, voxel);
            assert(full.volume == distributed.volume);
            if (full.volume <
                0.125 * (1.0 - SurfelTolerances{}.fluid_zero_fraction)) {
              assert(full.centroid == distributed.centroid);
            }
          }
        }
      }
    }
    auto const routed_surface = BuildRoutedConvexSurface(
        StlShard{tetrahedron.size(), tetrahedron_shard},
        {{&boxes, &mapping, &geometry}});
    PreparedConvexSurface const full_cells(tetrahedron, surface_bounds,
                                           {1.0, 1.0, 1.0});
    PreparedConvexSurface const routed_cells(
        routed_surface.Triangles(), routed_surface.Bounds(), {1.0, 1.0, 1.0});
    for (int box_id : owned_boxes) {
      auto const& box = boxes[box_id];
      CellRegion const region{
          {box.smallEnd(0), box.smallEnd(1), box.smallEnd(2)},
          {box.bigEnd(0), box.bigEnd(1), box.bigEnd(2)},
          {0.0, 0.0, 0.0},
          {1.0, 1.0, 1.0}};
      auto const reference_cells = full_cells.BuildCells(region);
      auto const distributed_cells = routed_cells.BuildCells(region);
      assert(reference_cells.size() == distributed_cells.size());
      for (std::size_t position = 0; position < reference_cells.size();
           ++position) {
        assert(reference_cells[position].cell ==
               distributed_cells[position].cell);
        assert(reference_cells[position].volume ==
               distributed_cells[position].volume);
        assert(reference_cells[position].centroid ==
               distributed_cells[position].centroid);
      }
      for (int k = box.smallEnd(2); k <= box.bigEnd(2); ++k) {
        for (int j = box.smallEnd(1); j <= box.bigEnd(1); ++j) {
          for (int i = box.smallEnd(0); i <= box.bigEnd(0); ++i) {
            VoxelBox const voxel{{double(i), double(j), double(k)},
                                 {double(i + 1), double(j + 1), double(k + 1)}};
            auto const full = ConvexFluidVoxelMoment(tetrahedron, voxel);
            auto const distributed = ConvexFluidVoxelMoment(planes, voxel);
            bool const has_nontrivial_solid =
                full.volume < 1.0 - SurfelTolerances{}.fluid_zero_fraction;
            if (full.volume != distributed.volume ||
                (has_nontrivial_solid &&
                 full.centroid != distributed.centroid)) {
              std::cerr << std::setprecision(17) << "rank=" << rank
                        << " voxel=" << i << ',' << j << ',' << k
                        << " volume=" << full.volume << '/'
                        << distributed.volume
                        << " centroid=" << full.centroid[0] << ','
                        << full.centroid[1] << ',' << full.centroid[2] << '/'
                        << distributed.centroid[0] << ','
                        << distributed.centroid[1] << ','
                        << distributed.centroid[2] << " ids=";
              for (auto const& plane : planes) {
                std::cerr << plane.id << ',';
              }
              std::cerr << '\n';
            }
            assert(full.volume == distributed.volume);
            if (has_nontrivial_solid) {
              assert(full.centroid == distributed.centroid);
            }
          }
        }
      }
    }
  }
  amrex::Finalize();
}
