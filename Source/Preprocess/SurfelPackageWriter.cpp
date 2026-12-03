#include "SurfelPackageWriter.H"
#include "SurfelFluidCells.H"
#include "SurfelPlan.H"

#include <AMReX_MFIter.H>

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

} // namespace

std::vector<SurfelBoxData>
BuildConvexSurfelBoxData(amrex::MultiFab const& macro_field,
                         amrex::Geometry const& geometry,
                         std::vector<SurfaceTriangle> const& triangles) {
  ValidateClosedSurface(triangles);
  std::vector<SurfelBoxData> local_boxes;
  for (amrex::MFIter mfi(macro_field, false); mfi.isValid(); ++mfi) {
    CellRegion const region = MakeRegion(mfi.validbox(), geometry);
    auto surfels = BuildLocalSurfels(triangles, region);
    auto plan =
        BuildDirectionalSurfels(surfels, region.domain_lower, region.cell_size);
    auto fluid_cells = BuildConvexFluidCells(triangles, region);
    SurfelBoxData box_data{mfi.index(), {}, {}};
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
    local_boxes.push_back(std::move(box_data));
  }
  return local_boxes;
}

std::vector<SurfelBoxData>
BuildConvexFluidBoxData(amrex::MultiFab const& macro_field,
                        amrex::Geometry const& geometry,
                        std::vector<SurfaceTriangle> const& triangles,
                        amrex::BoxArray const& covered_by_child) {
  ValidateClosedSurface(triangles);
  std::vector<SurfelBoxData> local_boxes;
  for (amrex::MFIter mfi(macro_field, false); mfi.isValid(); ++mfi) {
    CellRegion const region = MakeRegion(mfi.validbox(), geometry);
    auto fluid_cells = BuildConvexFluidCells(triangles, region);
    SurfelBoxData box_data{mfi.index(), {}, {}};
    box_data.fluid_cells.reserve(fluid_cells.size());
    for (FluidCell const& fluid : fluid_cells) {
      amrex::IntVect const cell(
          AMREX_D_DECL(fluid.cell[0], fluid.cell[1], fluid.cell[2]));
      if (!covered_by_child.contains(cell)) {
        box_data.fluid_cells.push_back(
            {fluid.cell, fluid.volume, fluid.centroid});
      }
    }
    local_boxes.push_back(std::move(box_data));
  }
  return local_boxes;
}

} // namespace lbm3d::preprocess
