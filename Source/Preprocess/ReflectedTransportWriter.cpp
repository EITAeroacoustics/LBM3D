#include "ReflectedTransportWriter.H"

#include "DistributedRecords.H"
#include "PopulationGradientPlan.H"
#include "ReflectedTransportAudit.H"
#include "ReflectedTransportFragments.H"
#include "SurfelFluidCells.H"
#include "SurfelGeneration.H"
#include "SurfelPlan.H"

#include <D3Q19.H>
#include <ReflectedTransportPackage.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace lbm3d::preprocess {
namespace {

int FindBox(amrex::BoxArray const& boxes, CellIndex const& cell) {
  amrex::IntVect const index(AMREX_D_DECL(cell[0], cell[1], cell[2]));
  auto const intersections = boxes.intersections(amrex::Box(index, index));
  return intersections.size() == 1 ? intersections.front().first : -1;
}

CellRegion MakeRegion(amrex::Box const& box, amrex::Geometry const& geometry) {
  CellRegion region;
  for (int d = 0; d < 3; ++d) {
    region.lower[d] = box.smallEnd(d);
    region.upper[d] = box.bigEnd(d);
    region.domain_lower[d] = geometry.ProbLo(d);
    region.cell_size[d] = geometry.CellSize(d);
  }
  return region;
}

VoxelBox CellBox(CellIndex const& cell, CellRegion const& region) {
  VoxelBox box;
  for (int d = 0; d < 3; ++d) {
    box.lower[d] = region.domain_lower[d] + cell[d] * region.cell_size[d];
    box.upper[d] = box.lower[d] + region.cell_size[d];
  }
  return box;
}

class FluidLookup {
public:
  FluidLookup(std::vector<SurfaceTriangle> const& triangles,
              amrex::BoxArray const& boxes, amrex::Geometry const& geometry)
      : m_region(MakeRegion(boxes.minimalBox(), geometry)) {
    auto cells = BuildConvexFluidCells(triangles, m_region);
    for (FluidCell const& cell : cells) {
      m_affected.emplace(cell.cell, VolumeMoment{cell.volume, cell.centroid});
      m_affected_cells.push_back(cell.cell);
    }
  }

  VolumeMoment At(CellIndex const& cell) const {
    auto const found = m_affected.find(cell);
    if (found != m_affected.end()) {
      return found->second;
    }
    VolumeMoment full;
    full.volume =
        m_region.cell_size[0] * m_region.cell_size[1] * m_region.cell_size[2];
    for (int d = 0; d < 3; ++d) {
      full.centroid[d] =
          m_region.domain_lower[d] + (cell[d] + 0.5) * m_region.cell_size[d];
    }
    return full;
  }

  std::vector<CellIndex> const& AffectedCells() const {
    return m_affected_cells;
  }

private:
  CellRegion m_region;
  std::map<CellIndex, VolumeMoment> m_affected;
  std::vector<CellIndex> m_affected_cells;
};

struct PackedFragment {
  int source_box_id;
  int producer_box_id;
  CellIndex source_cell;
  int incoming_direction;
  CellIndex direct_target_cell;
  std::uint64_t triangle_id;
  CellIndex surfel_cell;
  int route_count;
  case_io::TransportMoment fluid;
  std::array<double, 6> central_second_moment;
};

struct PackedRoute {
  CellIndex target_cell;
  case_io::TransportMoment moment;
};

void PackFragment(std::vector<char>& bytes, int source_box_id,
                  case_io::TransportSourceFragment const& fragment) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      fragment.supports.size() == 1 && !fragment.reflected.empty() &&
          fragment.reflected.size() <= 9,
      "Each distributed transport fragment needs one support and 1-9 routes.");
  auto const& support = fragment.supports.front();
  PackedFragment const packed{source_box_id,
                              fragment.producer_box_id,
                              fragment.source_cell,
                              fragment.incoming_direction,
                              fragment.direct_target_cell,
                              support.triangle_id,
                              support.surfel_cell,
                              static_cast<int>(fragment.reflected.size()),
                              fragment.fluid,
                              support.central_second_moment};
  AppendRecord(bytes, packed);
  for (auto const& route : fragment.reflected) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        route.triangle_id == support.triangle_id &&
            route.surfel_cell == support.surfel_cell,
        "Distributed transport fragment route has the wrong Surfel key.");
    AppendRecord(bytes, PackedRoute{route.target_cell, route.moment});
  }
}

void UnpackFragments(
    ReceivedByteChunks const& received, amrex::BoxArray const& boxes,
    amrex::DistributionMapping const& mapping,
    std::vector<std::vector<case_io::TransportSourceFragment>>& by_source_box) {
  int const rank = amrex::ParallelDescriptor::MyProc();
  int const ranks = amrex::ParallelDescriptor::NProcs();
  for (int sender = 0; sender < ranks; ++sender) {
    std::size_t cursor = received.offsets[sender];
    std::size_t const end = received.offsets[sender + 1];
    while (cursor < end) {
      PackedFragment const packed =
          ReadRecord<PackedFragment>(received.bytes, cursor, end);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          packed.source_box_id >= 0 && packed.source_box_id < boxes.size() &&
              mapping[packed.source_box_id] == rank && packed.route_count > 0 &&
              packed.route_count <= 9 &&
              boxes[packed.source_box_id].contains(amrex::IntVect(
                  AMREX_D_DECL(packed.source_cell[0], packed.source_cell[1],
                               packed.source_cell[2]))),
          "Distributed transport fragment reached the wrong source box.");
      case_io::TransportSourceFragment fragment{
          packed.producer_box_id,
          packed.source_cell,
          packed.incoming_direction,
          packed.direct_target_cell,
          packed.fluid,
          {},
          {{packed.triangle_id, packed.surfel_cell,
            packed.central_second_moment}}};
      for (int index = 0; index < packed.route_count; ++index) {
        PackedRoute const route =
            ReadRecord<PackedRoute>(received.bytes, cursor, end);
        fragment.reflected.push_back({packed.triangle_id, packed.surfel_cell,
                                      route.target_cell, route.moment});
      }
      by_source_box[packed.source_box_id].push_back(std::move(fragment));
    }
  }
}

void CheckOutsideSponge(CellIndex const& cell,
                        amrex::Geometry const& fine_geometry,
                        amrex::Geometry const& coarse_geometry,
                        int inlet_sponge_width_cells,
                        int outlet_sponge_width_cells) {
  if (inlet_sponge_width_cells == 0 && outlet_sponge_width_cells == 0) {
    return;
  }
  double const lower =
      coarse_geometry.ProbLo(0) +
      (inlet_sponge_width_cells > 0 ? inlet_sponge_width_cells + 1 : 0) *
          coarse_geometry.CellSize(0);
  double const upper =
      coarse_geometry.ProbHi(0) -
      (outlet_sponge_width_cells > 0 ? outlet_sponge_width_cells + 1 : 0) *
          coarse_geometry.CellSize(0);
  double const cell_lower =
      fine_geometry.ProbLo(0) + cell[0] * fine_geometry.CellSize(0);
  double const cell_upper = cell_lower + fine_geometry.CellSize(0);
  if (cell_lower < lower || cell_upper > upper) {
    throw std::runtime_error(
        "Reflected source/gradient cell " + std::to_string(cell[0]) + "," +
        std::to_string(cell[1]) + "," + std::to_string(cell[2]) +
        " overlaps x-open sponge or its one-cell guard.");
  }
}

} // namespace

void WriteConvexReflectedTransportBoxes(
    std::string const& directory, int level,
    amrex::BoxArray const& finest_boxes,
    amrex::DistributionMapping const& finest_mapping,
    amrex::Geometry const& geometry, amrex::Geometry const& coarse_geometry,
    int inlet_sponge_width_cells, int outlet_sponge_width_cells,
    std::vector<SurfaceTriangle> const& triangles) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      level > 0 && inlet_sponge_width_cells >= 0 &&
          outlet_sponge_width_cells >= 0 && !triangles.empty(),
      "Reflected transport requires a refined convex surface.");
  ValidateClosedSurface(triangles);
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const rank = amrex::ParallelDescriptor::MyProc();
  FluidLookup const fluid(triangles, finest_boxes, geometry);
  Point3 domain_lower;
  Point3 cell_size;
  for (int d = 0; d < 3; ++d) {
    domain_lower[d] = geometry.ProbLo(d);
    cell_size[d] = geometry.CellSize(d);
  }
  double const cell_volume = cell_size[0] * cell_size[1] * cell_size[2];
  auto fluid_at = [&](CellIndex const& cell) { return fluid.At(cell); };
  std::map<CellIndex, int> box_cache;
  auto box_of = [&](CellIndex const& cell) {
    auto [entry, inserted] = box_cache.try_emplace(cell, -1);
    if (inserted) {
      entry->second = FindBox(finest_boxes, cell);
    }
    return entry->second;
  };
  auto valid_cell = [&](CellIndex const& cell) { return box_of(cell) >= 0; };
  std::vector<std::vector<case_io::TransportSourceFragment>> by_source_box(
      finest_boxes.size());
  {
    std::vector<std::vector<char>> outgoing(ranks);
    std::uint64_t local_roundoff_supports = 0;
    for (int box_id = 0; box_id < finest_boxes.size(); ++box_id) {
      if (finest_mapping[box_id] != rank) {
        continue;
      }
      CellRegion const region = MakeRegion(finest_boxes[box_id], geometry);
      auto const surfels = BuildLocalSurfels(triangles, region);
      auto const directions =
          BuildDirectionalSurfels(surfels, domain_lower, cell_size);
      auto fragments = BuildReflectedTransportFragments(
          box_id, surfels, directions, domain_lower, cell_size, fluid_at,
          valid_cell, &local_roundoff_supports);
      for (auto const& fragment : fragments) {
        int const source_box = box_of(fragment.source_cell);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            source_box >= 0,
            "Reflected transport source leaves the finest-level valid boxes.");
        PackFragment(outgoing[finest_mapping[source_box]], source_box,
                     fragment);
      }
    }
    std::uint64_t total_roundoff_supports = 0;
    MPI_Allreduce(&local_roundoff_supports, &total_roundoff_supports, 1,
                  MPI_UINT64_T, MPI_SUM,
                  amrex::ParallelDescriptor::Communicator());
    if (total_roundoff_supports > 0) {
      amrex::Print() << "V13 geometric-zero swept supports="
                     << total_roundoff_supports
                     << " (volume <= 64*epsilon^2*cell_volume)\n";
    }
    ReceivedByteChunks const received = ExchangeByteChunks(outgoing);
    UnpackFragments(received, finest_boxes, finest_mapping, by_source_box);
  }

  std::vector<case_io::ReflectedTransportBoxData> local_boxes;
  std::vector<Triangle> mesh;
  mesh.reserve(triangles.size());
  for (auto const& face : triangles) {
    mesh.push_back(face.geometry);
  }
  CellRegion const fine_region =
      MakeRegion(finest_boxes.minimalBox(), geometry);
  std::set<CellIndex> checked_zero_neighbors;
  for (int box_id = 0; box_id < finest_boxes.size(); ++box_id) {
    if (finest_mapping[box_id] != rank) {
      continue;
    }
    amrex::Box const& grid_box = finest_boxes[box_id];
    case_io::ReflectedTransportBoxData box;
    box.level = level;
    box.box_id = box_id;
    for (int d = 0; d < 3; ++d) {
      box.box_lower[d] = grid_box.smallEnd(d);
      box.box_upper[d] = grid_box.bigEnd(d);
      box.cell_size[d] = cell_size[d];
    }
    box.sources = MergeTransportSourceFragments(
        std::move(by_source_box[box_id]), cell_size,
        [&](CellIndex const& target) {
          return valid_cell(target) && fluid.At(target).volume == 0.0;
        });
    std::vector<CellIndex> gradient_sources;
    gradient_sources.reserve(box.sources.size());
    for (auto const& source : box.sources) {
      CheckOutsideSponge(source.source_cell, geometry, coarse_geometry,
                         inlet_sponge_width_cells, outlet_sponge_width_cells);
      for (auto const& target : source.targets) {
        CellIndex const even_slot{
            target.target_cell[0] - d3q19::cx[target.outgoing_direction],
            target.target_cell[1] - d3q19::cy[target.outgoing_direction],
            target.target_cell[2] - d3q19::cz[target.outgoing_direction]};
        bool const target_valid = valid_cell(target.target_cell);
        bool const even_slot_valid = valid_cell(even_slot);
        double const target_fluid =
            target_valid ? fluid.At(target.target_cell).volume : 0.0;
        if (!target_valid || !even_slot_valid || target_fluid <= 0.0) {
          std::ostringstream message;
          message.precision(17);
          message << "V13 transport source=" << source.source_cell[0] << ','
                  << source.source_cell[1] << ',' << source.source_cell[2]
                  << " q=" << source.incoming_direction
                  << " target=" << target.target_cell[0] << ','
                  << target.target_cell[1] << ',' << target.target_cell[2]
                  << " outgoing=" << target.outgoing_direction
                  << " target_valid=" << target_valid
                  << " even_slot_valid=" << even_slot_valid
                  << " target_fluid=" << target_fluid
                  << " route_volume=" << target.moment.volume;
          throw std::runtime_error(message.str());
        }
      }
      gradient_sources.push_back(source.source_cell);
      for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dz = -1; dz <= 1; ++dz) {
            CellIndex const neighbor{source.source_cell[0] + dx,
                                     source.source_cell[1] + dy,
                                     source.source_cell[2] + dz};
            if (!valid_cell(neighbor) || fluid.At(neighbor).volume != 0.0 ||
                !checked_zero_neighbors.insert(neighbor).second) {
              continue;
            }
            if (ConvexFluidVoxelMoment(mesh, CellBox(neighbor, fine_region))
                    .volume > fluid_zero_cutoff_fraction * cell_volume) {
              throw std::runtime_error(
                  "V13 gradient neighborhood has a positive thin-fluid cell " +
                  std::to_string(neighbor[0]) + "," +
                  std::to_string(neighbor[1]) + "," +
                  std::to_string(neighbor[2]) +
                  " classified as solid; resolve fluid cutoff first.");
            }
          }
        }
      }
    }
    auto stencils = BuildPopulationGradientPlan(std::move(gradient_sources),
                                                fluid_at, valid_cell);
    for (auto const& stencil : stencils) {
      case_io::GradientStencilData gradient{
          stencil.source_cell, stencil.source_coefficient, {}};
      for (auto const& neighbor : stencil.neighbors) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            valid_cell(neighbor.cell),
            "Reflected gradient neighbor leaves finest valid boxes.");
        CheckOutsideSponge(neighbor.cell, geometry, coarse_geometry,
                           inlet_sponge_width_cells, outlet_sponge_width_cells);
        gradient.neighbors.push_back({neighbor.cell, neighbor.coefficient});
      }
      box.gradients.push_back(std::move(gradient));
    }
    local_boxes.push_back(std::move(box));
  }
  ValidateReflectedTransportRows(local_boxes, finest_boxes, finest_mapping,
                                 fluid_at, fluid.AffectedCells(),
                                 cell_size[0] * cell_size[1] * cell_size[2]);
  for (auto& box : local_boxes) {
    case_io::WriteReflectedTransportBox(directory, std::move(box));
  }
  amrex::ParallelDescriptor::Barrier();
}

} // namespace lbm3d::preprocess
