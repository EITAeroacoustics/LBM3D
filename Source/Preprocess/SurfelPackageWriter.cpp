#include "SurfelPackageWriter.H"
#include "ParallelGeometry.H"
#include "SurfelFluidCells.H"
#include "SurfelGeneration.H"
#include "SurfelPlan.H"

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cstddef>
#include <utility>

namespace lbm3d::preprocess {
namespace {

CellRegion MakeRegion(amrex::Box const& box, amrex::Geometry const& geometry) {
  CellRegion region;
  for (int d = 0; d < 3; ++d) {
    region.domain_lower[d] = geometry.ProbLo(d);
    region.cell_size[d] = geometry.CellSize(d);
    region.lower[d] = box.smallEnd(d);
    region.upper[d] = box.bigEnd(d);
  }
  return region;
}

struct LocalBox {
  int id;
  CellRegion region;
};

std::vector<LocalBox> LocalBoxes(amrex::BoxArray const& grid_boxes,
                                 amrex::DistributionMapping const& mapping,
                                 amrex::Geometry const& geometry) {
  std::vector<LocalBox> boxes;
  int const rank = amrex::ParallelDescriptor::MyProc();
  for (int box_id = 0; box_id < grid_boxes.size(); ++box_id) {
    if (mapping[box_id] == rank) {
      boxes.push_back({box_id, MakeRegion(grid_boxes[box_id], geometry)});
    }
  }
  return boxes;
}

} // namespace

std::vector<SurfelBoxData> BuildConvexSurfelBoxData(
    amrex::BoxArray const& grid_boxes,
    amrex::DistributionMapping const& mapping, amrex::Geometry const& geometry,
    std::vector<SurfaceTriangle> const& triangles, unsigned geometry_workers,
    SurfelTolerances const& tolerances) {
  ValidateClosedSurface(triangles);
  auto const boxes = LocalBoxes(grid_boxes, mapping, geometry);
  if (boxes.empty()) {
    return {};
  }
  SurfaceBounds const bounds = ComputeSurfaceBounds(triangles);
  std::vector<SurfelBoxData> local_boxes(boxes.size());
  std::vector<std::size_t> active_positions;
  for (std::size_t position = 0; position < boxes.size(); ++position) {
    local_boxes[position] = {boxes[position].id, {}, {}};
    if (SurfaceMayOverlapRegion(bounds, boxes[position].region)) {
      active_positions.push_back(position);
    }
  }
  if (active_positions.empty()) {
    return local_boxes;
  }
  PreparedConvexSurface const fluid_surface(
      triangles,
      {geometry.CellSize(0), geometry.CellSize(1), geometry.CellSize(2)},
      tolerances);
  ParallelGeometry(
      active_positions.size(), geometry_workers,
      [&](std::size_t active_position) {
        std::size_t const position = active_positions[active_position];
        CellRegion const& region = boxes[position].region;
        auto surfels = BuildLocalSurfels(triangles, region, tolerances);
        auto plan = BuildDirectionalSurfels(surfels, region.domain_lower,
                                            region.cell_size, tolerances);
        auto fluid_cells = fluid_surface.BuildCells(region);
        SurfelBoxData box_data{boxes[position].id, {}, {}};
        box_data.fluid_cells.reserve(fluid_cells.size());
        for (FluidCell const& fluid : fluid_cells) {
          box_data.fluid_cells.push_back(
              {fluid.cell, fluid.volume, fluid.centroid});
        }
        box_data.directions.reserve(plan.size());
        for (DirectionalSurfel const& directional : plan) {
          SurfelDirectionData data{directional.triangle_id,
                                   directional.surfel_cell,
                                   directional.incoming_direction,
                                   directional.centroid,
                                   directional.normal,
                                   directional.area,
                                   {}};
          data.supports.reserve(directional.supports.size());
          for (SurfelOverlap const& support : directional.supports) {
            data.supports.push_back({support.source_cell, support.moment.volume,
                                     support.moment.centroid});
          }
          box_data.directions.push_back(std::move(data));
        }
        local_boxes[position] = std::move(box_data);
      });
  return local_boxes;
}

std::vector<SurfelBoxData> BuildConvexFluidBoxData(
    amrex::BoxArray const& grid_boxes,
    amrex::DistributionMapping const& mapping, amrex::Geometry const& geometry,
    std::vector<SurfaceTriangle> const& triangles,
    amrex::BoxArray const& covered_by_child, unsigned geometry_workers,
    SurfelTolerances const& tolerances) {
  ValidateClosedSurface(triangles);
  auto const boxes = LocalBoxes(grid_boxes, mapping, geometry);
  if (boxes.empty()) {
    return {};
  }
  SurfaceBounds const bounds = ComputeSurfaceBounds(triangles);
  std::vector<SurfelBoxData> local_boxes(boxes.size());
  std::vector<std::size_t> active_positions;
  for (std::size_t position = 0; position < boxes.size(); ++position) {
    local_boxes[position] = {boxes[position].id, {}, {}};
    if (SurfaceMayOverlapRegion(bounds, boxes[position].region)) {
      active_positions.push_back(position);
    }
  }
  if (active_positions.empty()) {
    return local_boxes;
  }
  PreparedConvexSurface const fluid_surface(
      triangles,
      {geometry.CellSize(0), geometry.CellSize(1), geometry.CellSize(2)},
      tolerances);
  constexpr std::size_t batch_size = 8;
  for (std::size_t first = 0; first < active_positions.size();
       first += batch_size) {
    std::size_t const count =
        std::min(batch_size, active_positions.size() - first);
    std::vector<std::vector<FluidCell>> fluid_by_box(count);
    ParallelGeometry(count, geometry_workers, [&](std::size_t offset) {
      std::size_t const position = active_positions[first + offset];
      fluid_by_box[offset] = fluid_surface.BuildCells(boxes[position].region);
    });
    for (std::size_t offset = 0; offset < count; ++offset) {
      std::size_t const position = active_positions[first + offset];
      auto const& fluid_cells = fluid_by_box[offset];
      auto& box_data = local_boxes[position];
      box_data.fluid_cells.reserve(fluid_cells.size());
      for (FluidCell const& fluid : fluid_cells) {
        amrex::IntVect const cell(
            AMREX_D_DECL(fluid.cell[0], fluid.cell[1], fluid.cell[2]));
        if (!covered_by_child.contains(cell)) {
          box_data.fluid_cells.push_back(
              {fluid.cell, fluid.volume, fluid.centroid});
        }
      }
    }
  }
  return local_boxes;
}

} // namespace lbm3d::preprocess
