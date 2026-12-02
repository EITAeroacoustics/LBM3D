#include "SurfelPackageWriter.H"
#include "SurfelFluidCells.H"
#include "SurfelPlan.H"

#include <AMReX_MFIter.H>

#include <utility>

namespace lbm3d::preprocess {

std::vector<SurfelBoxData>
BuildConvexSurfelBoxData(amrex::MultiFab const& macro_field,
                         amrex::Geometry const& geometry,
                         std::vector<SurfaceTriangle> const& triangles) {
  ValidateClosedSurface(triangles);
  Point3 domain_lower{};
  Point3 cell_size{};
  for (int d = 0; d < 3; ++d) {
    domain_lower[d] = geometry.ProbLo(d);
    cell_size[d] = geometry.CellSize(d);
  }
  std::vector<SurfelBoxData> local_boxes;
  for (amrex::MFIter mfi(macro_field, false); mfi.isValid(); ++mfi) {
    amrex::Box const& box = mfi.validbox();
    CellRegion region;
    region.domain_lower = domain_lower;
    region.cell_size = cell_size;
    for (int d = 0; d < 3; ++d) {
      region.lower[d] = box.smallEnd(d);
      region.upper[d] = box.bigEnd(d);
    }
    auto surfels = BuildLocalSurfels(triangles, region);
    auto plan = BuildDirectionalSurfels(surfels, domain_lower, cell_size);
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

} // namespace lbm3d::preprocess
