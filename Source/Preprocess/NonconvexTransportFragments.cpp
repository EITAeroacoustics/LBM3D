#include "NonconvexTransportFragments.H"

#include <D3Q19.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace lbm3d::preprocess {
namespace {

double Dot(Point3 const& a, Point3 const& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

VoxelBox CellVoxel(CellIndex const& cell, Point3 const& domain_lower,
                   Point3 const& cell_size) {
  VoxelBox voxel;
  for (int axis = 0; axis < 3; ++axis) {
    voxel.lower[axis] = domain_lower[axis] + cell[axis] * cell_size[axis];
    voxel.upper[axis] = voxel.lower[axis] + cell_size[axis];
  }
  return voxel;
}

std::string CellLabel(CellIndex const& cell) {
  return std::to_string(cell[0]) + "," + std::to_string(cell[1]) + "," +
         std::to_string(cell[2]);
}

} // namespace

std::vector<case_io::TransportSourceFragment> BuildNonconvexSourceFragments(
    int source_box_id, CellIndex const& source_cell, Point3 const& domain_lower,
    Point3 const& cell_size, VolumeMoment const& source_fluid,
    std::vector<ConvexPolyhedron> const& fluid_regions,
    std::vector<SurfelRecord> const& nearby_surfels,
    FluidCellMoment const& fluid_at, ValidGridCell const& valid_cell,
    SurfelTolerances const& tolerances) {
  if (source_fluid.volume <= 0.0) {
    return {};
  }
  VoxelBox const source_voxel = CellVoxel(source_cell, domain_lower, cell_size);
  double const cell_volume = cell_size[0] * cell_size[1] * cell_size[2];
  double const geometric_zero =
      geometric_zero_epsilon_squared * std::numeric_limits<double>::epsilon() *
      std::numeric_limits<double>::epsilon() * cell_volume;
  case_io::TransportMoment fluid;
  fluid.volume = source_fluid.volume;
  for (int axis = 0; axis < 3; ++axis) {
    fluid.first_moment[axis] =
        source_fluid.volume *
        (source_fluid.centroid[axis] - source_voxel.lower[axis]);
  }
  std::vector<SurfelRecord const*> nearby;
  nearby.reserve(nearby_surfels.size());
  for (SurfelRecord const& surfel : nearby_surfels) {
    nearby.push_back(&surfel);
  }
  std::vector<case_io::TransportSourceFragment> fragments;
  for (int q = 1; q < d3q19::ndir; ++q) {
    CellIndex const direction{d3q19::cx[q], d3q19::cy[q], d3q19::cz[q]};
    Point3 const displacement{direction[0] * cell_size[0],
                              direction[1] * cell_size[1],
                              direction[2] * cell_size[2]};
    double const length = std::sqrt(Dot(displacement, displacement));
    CellIndex const direct_target{source_cell[0] + direction[0],
                                  source_cell[1] + direction[1],
                                  source_cell[2] + direction[2]};
    for (SurfelRecord const& surfel : nearby_surfels) {
      if (Dot(surfel.geometry.normal, displacement) >=
          -tolerances.grazing_fraction * length) {
        continue;
      }
      auto const pieces =
          BuildFirstHitSupportPieces(surfel, nearby, displacement, source_voxel,
                                     fluid_regions, tolerances);
      SweptVolumeMoments const support =
          FirstHitSupportMoments(pieces, source_voxel);
      if (support.volume <= geometric_zero) {
        continue;
      }
      auto const routes =
          BuildFirstHitTargetRoutes(pieces, surfel, source_cell, direction,
                                    domain_lower, cell_size, tolerances);
      case_io::TransportSourceFragment fragment;
      fragment.producer_box_id = source_box_id;
      fragment.source_cell = source_cell;
      fragment.incoming_direction = q;
      fragment.direct_target_cell = direct_target;
      fragment.fluid = fluid;
      auto const& second = support.central_second_moment;
      fragment.supports.push_back(
          {surfel.triangle_id,
           surfel.cell,
           {second.xx, second.xy, second.xz, second.yy, second.yz, second.zz}});
      double target_volume = 0.0;
      Point3 target_first{};
      for (FirstHitTargetRoute const& route : routes) {
        CellIndex const predecessor{route.cell[0] + direction[0],
                                    route.cell[1] + direction[1],
                                    route.cell[2] + direction[2]};
        if (!valid_cell(route.cell) || !valid_cell(predecessor) ||
            fluid_at(route.cell).volume <= 0.0) {
          throw std::runtime_error(
              "Nonconvex reflected route from " + CellLabel(source_cell) +
              " q=" + std::to_string(q) + " enters invalid target " +
              CellLabel(route.cell) + "; refine the geometry or patch.");
        }
        target_volume += route.moments.volume;
        for (int axis = 0; axis < 3; ++axis) {
          target_first[axis] += route.moments.first_moment[axis];
        }
        fragment.reflected.push_back(
            {surfel.triangle_id,
             surfel.cell,
             route.cell,
             {route.moments.volume, route.moments.first_moment}});
      }
      double const tolerance =
          std::max(tolerances.target_partition_fraction * support.volume,
                   target_partition_guard_ulps *
                       std::numeric_limits<double>::epsilon() * cell_volume);
      if (std::abs(target_volume - support.volume) > tolerance) {
        std::ostringstream message;
        message.precision(17);
        message << "Nonconvex reflected target volume does not close: source="
                << CellLabel(source_cell) << " q=" << q
                << " triangle=" << surfel.triangle_id
                << " support=" << support.volume
                << " targets=" << target_volume;
        throw std::runtime_error(message.str());
      }
      for (int axis = 0; axis < 3; ++axis) {
        if (std::abs(target_first[axis] - support.first_moment[axis]) >
            tolerance * cell_size[axis]) {
          throw std::runtime_error(
              "Nonconvex reflected target first moment does not close: " +
              CellLabel(source_cell) + " q=" + std::to_string(q));
        }
      }
      fragments.push_back(std::move(fragment));
    }
  }
  return fragments;
}

} // namespace lbm3d::preprocess
