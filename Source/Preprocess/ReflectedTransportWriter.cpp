#include "ReflectedTransportWriter.H"

#include "DistributedRecords.H"
#include "ParallelGeometry.H"
#include "PopulationGradientPlan.H"
#include "ReflectedTransportAudit.H"
#include "ReflectedTransportFragments.H"
#include "SurfelFluidCells.H"
#include "SurfelGeneration.H"
#include "SurfelPlan.H"

#include <CasePackage.H>
#include <D3Q19.H>
#include <ReflectedTransportPackage.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace lbm3d::preprocess {
namespace {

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
  FluidLookup(std::string const& directory, int level,
              amrex::BoxArray const& boxes,
              amrex::DistributionMapping const& mapping,
              amrex::Geometry const& geometry)
      : m_region(MakeRegion(boxes.minimalBox(), geometry)) {
    int const rank = amrex::ParallelDescriptor::MyProc();
    int const ranks = amrex::ParallelDescriptor::NProcs();
    std::vector<std::vector<char>> outgoing(ranks);
    auto retain_cell = [&](CellIndex const& cell, double volume,
                           Point3 const& centroid) {
      auto [entry, inserted] =
          m_affected.emplace(cell, VolumeMoment{volume, centroid});
      (void)entry;
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          inserted, "Reflected fluid cell was routed more than once.");
      m_affected_cells.push_back(cell);
    };
    auto route_cell = [&](SurfelFluidCellData const& cell) {
      amrex::IntVect const index(
          AMREX_D_DECL(cell.cell[0], cell.cell[1], cell.cell[2]));
      // A facet's source, reflected target and gradient neighbors lie within
      // two cells of its producer or source box.
      amrex::Box neighborhood(index, index);
      neighborhood.grow(2);
      auto const intersections = boxes.intersections(neighborhood);
      std::vector<int> destinations;
      destinations.reserve(intersections.size());
      for (auto const& intersection : intersections) {
        destinations.push_back(mapping[intersection.first]);
      }
      std::sort(destinations.begin(), destinations.end());
      destinations.erase(std::unique(destinations.begin(), destinations.end()),
                         destinations.end());
      for (int destination : destinations) {
        if (destination == rank) {
          retain_cell(cell.cell, cell.volume, cell.centroid);
        } else {
          AppendRecord(outgoing[destination],
                       FluidCell{cell.cell, cell.volume, cell.centroid});
        }
      }
    };
    // The package already holds every affected valid cell. Transport queries
    // exclude sparse-layout gaps, and full-fluid cells remain implicit.
    for (int box_id = 0; box_id < boxes.size(); ++box_id) {
      if (mapping[box_id] != rank) {
        continue;
      }
      for (SurfelFluidCellData const& cell :
           ReadRefinedSurfelFluidCells(directory, level, box_id)) {
        route_cell(cell);
      }
    }
    if (ranks > 1) {
      ReceivedByteChunks const received =
          ExchangeByteChunks(std::move(outgoing));
      for (int sender = 0; sender < ranks; ++sender) {
        std::size_t cursor = received.offsets[sender];
        std::size_t const end = received.offsets[sender + 1];
        while (cursor < end) {
          FluidCell const cell =
              ReadRecord<FluidCell>(received.bytes, cursor, end);
          retain_cell(cell.cell, cell.volume, cell.centroid);
        }
      }
    }
    std::sort(m_affected_cells.begin(), m_affected_cells.end(),
              [](CellIndex const& a, CellIndex const& b) {
                return std::tie(a[2], a[1], a[0]) < std::tie(b[2], b[1], b[0]);
              });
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
  std::unordered_map<CellIndex, VolumeMoment, CellHash> m_affected;
  std::vector<CellIndex> m_affected_cells;
};

struct PackedFragment {
  int source_box_id;
  int producer_box_id;
  CellIndex source_cell;
  int incoming_direction;
  std::uint64_t triangle_id;
  CellIndex surfel_cell;
  int route_count;
  std::array<double, 6> central_second_moment;
};

struct PackedRoute {
  CellIndex target_cell;
  case_io::TransportMoment moment;
};

void ValidateFragment(case_io::TransportSourceFragment const& fragment) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      fragment.supports.size() == 1 && !fragment.reflected.empty() &&
          fragment.reflected.size() <= 9,
      "Each distributed transport fragment needs one support and 1-9 routes.");
  auto const& support = fragment.supports.front();
  for (auto const& route : fragment.reflected) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        route.triangle_id == support.triangle_id &&
            route.surfel_cell == support.surfel_cell,
        "Distributed transport fragment route has the wrong Surfel key.");
  }
}

void PackFragment(std::vector<char>& bytes, int source_box_id,
                  case_io::TransportSourceFragment const& fragment) {
  auto const& support = fragment.supports.front();
  PackedFragment const packed{source_box_id,
                              fragment.producer_box_id,
                              fragment.source_cell,
                              fragment.incoming_direction,
                              support.triangle_id,
                              support.surfel_cell,
                              static_cast<int>(fragment.reflected.size()),
                              support.central_second_moment};
  AppendRecord(bytes, packed);
  for (auto const& route : fragment.reflected) {
    AppendRecord(bytes, PackedRoute{route.target_cell, route.moment});
  }
}

void UnpackFragments(
    ReceivedByteChunks const& received, amrex::BoxArray const& boxes,
    amrex::DistributionMapping const& mapping, FluidLookup const& fluid,
    CellRegion const& region,
    std::unordered_map<int, std::size_t> const& owned_position,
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
              packed.route_count <= 9 && packed.incoming_direction > 0 &&
              packed.incoming_direction < d3q19::ndir &&
              boxes[packed.source_box_id].contains(amrex::IntVect(
                  AMREX_D_DECL(packed.source_cell[0], packed.source_cell[1],
                               packed.source_cell[2]))),
          "Distributed transport fragment reached the wrong source box.");
      CellIndex const direct_target{
          packed.source_cell[0] + d3q19::cx[packed.incoming_direction],
          packed.source_cell[1] + d3q19::cy[packed.incoming_direction],
          packed.source_cell[2] + d3q19::cz[packed.incoming_direction]};
      // FluidLookup already routes each affected source cell to its owner.
      VolumeMoment const source_fluid = fluid.At(packed.source_cell);
      Point3 const source_lower = CellBox(packed.source_cell, region).lower;
      case_io::TransportMoment fluid_moment;
      fluid_moment.volume = source_fluid.volume;
      for (int d = 0; d < 3; ++d) {
        fluid_moment.first_moment[d] =
            source_fluid.volume * (source_fluid.centroid[d] - source_lower[d]);
      }
      case_io::TransportSourceFragment fragment{
          packed.producer_box_id,
          packed.source_cell,
          packed.incoming_direction,
          direct_target,
          fluid_moment,
          {},
          {{packed.triangle_id, packed.surfel_cell,
            packed.central_second_moment}}};
      for (int index = 0; index < packed.route_count; ++index) {
        PackedRoute const route =
            ReadRecord<PackedRoute>(received.bytes, cursor, end);
        fragment.reflected.push_back({packed.triangle_id, packed.surfel_cell,
                                      route.target_cell, route.moment});
      }
      by_source_box[owned_position.at(packed.source_box_id)].push_back(
          std::move(fragment));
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
    std::vector<SurfaceTriangle> const& triangles, unsigned geometry_workers,
    SurfelTolerances const& tolerances) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      level > 0 && inlet_sponge_width_cells >= 0 &&
          outlet_sponge_width_cells >= 0 && !triangles.empty(),
      "Reflected transport requires a refined convex surface.");
  ValidateClosedSurface(triangles);
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const rank = amrex::ParallelDescriptor::MyProc();
  double const fluid_start = amrex::second();
  FluidLookup const fluid(directory, level, finest_boxes, finest_mapping,
                          geometry);
  double const fluid_seconds = amrex::second() - fluid_start;
  Point3 domain_lower;
  Point3 cell_size;
  for (int d = 0; d < 3; ++d) {
    domain_lower[d] = geometry.ProbLo(d);
    cell_size[d] = geometry.CellSize(d);
  }
  double const cell_volume = cell_size[0] * cell_size[1] * cell_size[2];
  CellRegion const fine_region =
      MakeRegion(finest_boxes.minimalBox(), geometry);
  auto fluid_at = [&](CellIndex const& cell) { return fluid.At(cell); };
  std::vector<int> owned_boxes;
  for (int box_id = 0; box_id < finest_boxes.size(); ++box_id) {
    if (finest_mapping[box_id] == rank) {
      owned_boxes.push_back(box_id);
    }
  }
  std::unordered_map<int, std::size_t> owned_position;
  owned_position.reserve(owned_boxes.size());
  for (std::size_t position = 0; position < owned_boxes.size(); ++position) {
    owned_position.emplace(owned_boxes[position], position);
  }
  std::vector<std::vector<case_io::TransportSourceFragment>> by_source_box(
      owned_boxes.size());
  double fragment_seconds = 0.0;
  double exchange_seconds = 0.0;
  {
    std::uint64_t local_roundoff_supports = 0;
    std::uint64_t local_swept_reference_fallbacks = 0;
    std::uint64_t local_target_reference_fallbacks = 0;
    struct BoxFragments {
      std::vector<std::vector<char>> outgoing;
      std::vector<std::pair<int, case_io::TransportSourceFragment>> local;
      std::uint64_t roundoff_supports = 0;
      std::uint64_t swept_reference_fallbacks = 0;
      std::uint64_t target_reference_fallbacks = 0;
      double surfel_seconds = 0.0;
      double direction_seconds = 0.0;
      double moment_seconds = 0.0;
      double evaluation_seconds = 0.0;
      double pack_seconds = 0.0;
    };
    struct BoxGeometry {
      std::vector<SurfelRecord> surfels;
      std::vector<DirectionalSurfel> directions;
      std::vector<ReflectedMomentJob> jobs;
      std::vector<ReflectedMomentResult> results;
      double surfel_seconds = 0.0;
      double direction_seconds = 0.0;
      double evaluation_seconds = 0.0;
    };
    double phase_parts[5]{};
    int const local_box_count = static_cast<int>(owned_boxes.size());
    int max_box_count = local_box_count;
    if (ranks > 1) {
      MPI_Allreduce(&local_box_count, &max_box_count, 1, MPI_INT, MPI_MAX,
                    amrex::ParallelDescriptor::Communicator());
    }
    constexpr int geometry_batch_size = 8;
    constexpr int geometry_batches_per_exchange = 4;
    std::vector<std::vector<char>> outgoing(ranks);
    for (int first = 0; first < max_box_count; first += geometry_batch_size) {
      double const batch_start = amrex::second();
      int const batch_count =
          std::max(0, std::min(geometry_batch_size, local_box_count - first));
      std::vector<BoxFragments> packed_boxes(batch_count);
      std::vector<BoxGeometry> box_geometry(batch_count);
      ParallelGeometry(
          box_geometry.size(), geometry_workers, [&](std::size_t offset) {
            CellRegion const region =
                MakeRegion(finest_boxes[owned_boxes[first + offset]], geometry);
            double const surfel_start = amrex::second();
            BoxGeometry& prepared = box_geometry[offset];
            prepared.surfels = BuildLocalSurfels(triangles, region, tolerances);
            double const direction_start = amrex::second();
            prepared.directions = BuildDirectionalSurfels(
                prepared.surfels, domain_lower, cell_size, tolerances);
            prepared.jobs = BuildReflectedMomentJobs(
                prepared.surfels, prepared.directions, domain_lower, cell_size);
            prepared.surfel_seconds = direction_start - surfel_start;
            prepared.direction_seconds = amrex::second() - direction_start;
          });
      for (BoxGeometry& prepared : box_geometry) {
        double const evaluation_start = amrex::second();
        prepared.results = EvaluateReflectedMoments(prepared.jobs, tolerances);
        prepared.evaluation_seconds = amrex::second() - evaluation_start;
        std::vector<ReflectedMomentJob>().swap(prepared.jobs);
      }
      std::mutex box_lookup_mutex;
      ParallelGeometry(batch_count, geometry_workers, [&](std::size_t offset) {
        int const position = first + offset;
        int const box_id = owned_boxes[position];
        double const moment_start = amrex::second();
        BoxFragments& packed = packed_boxes[offset];
        packed.outgoing.resize(ranks);
        std::unordered_map<CellIndex, int, CellHash> box_cache;
        auto box_of = [&](CellIndex const& cell) {
          auto [entry, inserted] = box_cache.try_emplace(cell, -1);
          if (inserted) {
            std::lock_guard<std::mutex> lock(box_lookup_mutex);
            entry->second = FindBox(finest_boxes, cell);
          }
          return entry->second;
        };
        auto valid_cell = [&](CellIndex const& cell) {
          return box_of(cell) >= 0;
        };
        auto fragments = BuildReflectedTransportFragmentsFromMoments(
            box_id, box_geometry[offset].surfels,
            box_geometry[offset].directions, domain_lower, cell_size, fluid_at,
            valid_cell, box_geometry[offset].results, &packed.roundoff_supports,
            &packed.swept_reference_fallbacks,
            &packed.target_reference_fallbacks, tolerances);
        // Packing only needs the completed fragments, not their geometry
        // inputs.
        std::vector<SurfelRecord>().swap(box_geometry[offset].surfels);
        std::vector<DirectionalSurfel>().swap(box_geometry[offset].directions);
        std::vector<ReflectedMomentResult>().swap(box_geometry[offset].results);
        double const pack_start = amrex::second();
        for (auto& fragment : fragments) {
          int const source_box = box_of(fragment.source_cell);
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
              source_box >= 0,
              "Reflected transport source leaves finest-level valid boxes.");
          ValidateFragment(fragment);
          int const destination = finest_mapping[source_box];
          if (destination == rank) {
            // Only cross-rank fragments need byte serialization.
            packed.local.emplace_back(source_box, std::move(fragment));
          } else {
            PackFragment(packed.outgoing[destination], source_box, fragment);
          }
        }
        packed.surfel_seconds = box_geometry[offset].surfel_seconds;
        packed.direction_seconds = box_geometry[offset].direction_seconds;
        packed.moment_seconds =
            box_geometry[offset].evaluation_seconds + pack_start - moment_start;
        packed.evaluation_seconds = box_geometry[offset].evaluation_seconds;
        packed.pack_seconds = amrex::second() - pack_start;
      });
      for (BoxFragments& packed : packed_boxes) {
        for (auto& [source_box, fragment] : packed.local) {
          by_source_box[owned_position.at(source_box)].push_back(
              std::move(fragment));
        }
        // Later producer boxes must not retain this batch's moved storage.
        std::vector<std::pair<int, case_io::TransportSourceFragment>>().swap(
            packed.local);
        local_roundoff_supports += packed.roundoff_supports;
        local_swept_reference_fallbacks += packed.swept_reference_fallbacks;
        local_target_reference_fallbacks += packed.target_reference_fallbacks;
        phase_parts[0] += packed.surfel_seconds;
        phase_parts[1] += packed.direction_seconds;
        phase_parts[2] += packed.moment_seconds;
        phase_parts[3] += packed.evaluation_seconds;
        phase_parts[4] += packed.pack_seconds;
        for (int destination = 0; destination < ranks; ++destination) {
          auto& bytes = packed.outgoing[destination];
          outgoing[destination].insert(outgoing[destination].end(),
                                       bytes.begin(), bytes.end());
          std::vector<char>().swap(bytes);
        }
      }
      fragment_seconds += amrex::second() - batch_start;
      int const completed_batches = first / geometry_batch_size + 1;
      if (ranks > 1 &&
          (completed_batches % geometry_batches_per_exchange == 0 ||
           first + geometry_batch_size >= max_box_count)) {
        double const exchange_start = amrex::second();
        ReceivedByteChunks const received =
            ExchangeByteChunks(std::move(outgoing));
        UnpackFragments(received, finest_boxes, finest_mapping, fluid,
                        fine_region, owned_position, by_source_box);
        outgoing = std::vector<std::vector<char>>(ranks);
        exchange_seconds += amrex::second() - exchange_start;
      }
    }
    double const summary_start = amrex::second();
    std::uint64_t total_roundoff_supports = 0;
    MPI_Allreduce(&local_roundoff_supports, &total_roundoff_supports, 1,
                  MPI_UINT64_T, MPI_SUM,
                  amrex::ParallelDescriptor::Communicator());
    if (total_roundoff_supports > 0) {
      amrex::Print() << "V13 geometric-zero swept supports="
                     << total_roundoff_supports
                     << " (volume <= " << geometric_zero_epsilon_squared
                     << "*epsilon^2*cell_volume)\n";
    }
    std::uint64_t fallback_counts[2]{local_swept_reference_fallbacks,
                                     local_target_reference_fallbacks};
    MPI_Allreduce(MPI_IN_PLACE, fallback_counts, 2, MPI_UINT64_T, MPI_SUM,
                  amrex::ParallelDescriptor::Communicator());
    amrex::Print() << "V13 reflected moment reference fallbacks: swept="
                   << fallback_counts[0] << " target=" << fallback_counts[1]
                   << '\n';
    double rank_max_parts[5]{};
    MPI_Allreduce(phase_parts, rank_max_parts, 5, MPI_DOUBLE, MPI_MAX,
                  amrex::ParallelDescriptor::Communicator());
    amrex::Print() << "PREPROCESS fragment task-work seconds rank-max: surfels="
                   << rank_max_parts[0] << " directions=" << rank_max_parts[1]
                   << " moments=" << rank_max_parts[2]
                   << " evaluation=" << rank_max_parts[3]
                   << " pack=" << rank_max_parts[4] << '\n';
    fragment_seconds += amrex::second() - summary_start;
  }

  double const assembly_start = amrex::second();
  std::deque<ReflectedAuditRecord> audit_records;
  std::vector<CellIndex> zero_neighbors;
  double write_seconds = 0.0;
  std::vector<Triangle> mesh;
  mesh.reserve(triangles.size());
  for (auto const& face : triangles) {
    mesh.push_back(face.geometry);
  }
  // Bound the number of complete box plans resident during assembly.
  constexpr int assembly_batch_size = 8;
  for (int first = 0; first < static_cast<int>(owned_boxes.size());
       first += assembly_batch_size) {
    int const batch_count = std::min(
        assembly_batch_size, static_cast<int>(owned_boxes.size()) - first);
    std::vector<case_io::ReflectedTransportBoxData> local_boxes(batch_count);
    std::vector<std::unordered_set<CellIndex, CellHash>> zero_neighbors_by_box(
        batch_count);
    std::mutex assembly_box_lookup_mutex;
    ParallelGeometry(batch_count, geometry_workers, [&](std::size_t offset) {
      std::size_t const position = first + offset;
      int const box_id = owned_boxes[position];
      std::unordered_map<CellIndex, int, CellHash> box_cache;
      auto box_of = [&](CellIndex const& cell) {
        auto [entry, inserted] = box_cache.try_emplace(cell, -1);
        if (inserted) {
          std::lock_guard<std::mutex> lock(assembly_box_lookup_mutex);
          entry->second = FindBox(finest_boxes, cell);
        }
        return entry->second;
      };
      auto valid_cell = [&](CellIndex const& cell) {
        return box_of(cell) >= 0;
      };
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
          std::move(by_source_box[position]), cell_size,
          [&](CellIndex const& target) {
            return valid_cell(target) && fluid.At(target).volume == 0.0;
          });
      std::vector<CellIndex> gradient_sources;
      gradient_sources.reserve(box.sources.size());
      auto& zero_neighbors = zero_neighbors_by_box[offset];
      for (auto const& source : box.sources) {
        CheckOutsideSponge(source.source_cell, geometry, coarse_geometry,
                           inlet_sponge_width_cells, outlet_sponge_width_cells);
        for (auto const& target : source.targets) {
          CellIndex const predecessor{
              target.target_cell[0] - d3q19::cx[target.outgoing_direction],
              target.target_cell[1] - d3q19::cy[target.outgoing_direction],
              target.target_cell[2] - d3q19::cz[target.outgoing_direction]};
          bool const target_valid = valid_cell(target.target_cell);
          bool const predecessor_valid = valid_cell(predecessor);
          double const target_fluid =
              target_valid ? fluid.At(target.target_cell).volume : 0.0;
          if (!target_valid || !predecessor_valid || target_fluid <= 0.0) {
            std::ostringstream message;
            message.precision(17);
            message << "V13 transport source=" << source.source_cell[0] << ','
                    << source.source_cell[1] << ',' << source.source_cell[2]
                    << " q=" << source.incoming_direction
                    << " target=" << target.target_cell[0] << ','
                    << target.target_cell[1] << ',' << target.target_cell[2]
                    << " outgoing=" << target.outgoing_direction
                    << " target_valid=" << target_valid
                    << " predecessor_valid=" << predecessor_valid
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
              if (!valid_cell(neighbor) || fluid.At(neighbor).volume != 0.0) {
                continue;
              }
              zero_neighbors.insert(neighbor);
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
          if (!valid_cell(neighbor.cell)) {
            throw std::runtime_error(
                "Reflected gradient neighbor leaves finest valid boxes.");
          }
          CheckOutsideSponge(neighbor.cell, geometry, coarse_geometry,
                             inlet_sponge_width_cells,
                             outlet_sponge_width_cells);
          gradient.neighbors.push_back({neighbor.cell, neighbor.coefficient});
        }
        box.gradients.push_back(std::move(gradient));
      }
      local_boxes[offset] = std::move(box);
    });
    for (std::size_t offset = 0; offset < local_boxes.size(); ++offset) {
      AppendReflectedAuditRecords(audit_records, local_boxes[offset],
                                  finest_boxes, finest_mapping);
      auto& per_box = zero_neighbors_by_box[offset];
      zero_neighbors.insert(zero_neighbors.end(), per_box.begin(),
                            per_box.end());
    }
    double const batch_write_start = amrex::second();
    for (auto& box : local_boxes) {
      case_io::WriteReflectedTransportBox(directory, std::move(box));
    }
    write_seconds += amrex::second() - batch_write_start;
  }
  std::sort(zero_neighbors.begin(), zero_neighbors.end());
  zero_neighbors.erase(
      std::unique(zero_neighbors.begin(), zero_neighbors.end()),
      zero_neighbors.end());
  ParallelGeometry(
      zero_neighbors.size(), geometry_workers, [&](std::size_t position) {
        CellIndex const& neighbor = zero_neighbors[position];
        if (ConvexFluidVoxelMoment(mesh, CellBox(neighbor, fine_region))
                .volume > tolerances.fluid_zero_fraction * cell_volume) {
          throw std::runtime_error(
              "V13 gradient neighborhood has a positive thin-fluid cell " +
              std::to_string(neighbor[0]) + "," + std::to_string(neighbor[1]) +
              "," + std::to_string(neighbor[2]) +
              " classified as solid; resolve fluid cutoff first.");
        }
      });
  double const audit_start = amrex::second();
  ValidateReflectedTransportRows(
      std::move(audit_records), finest_boxes, finest_mapping, fluid_at,
      fluid.AffectedCells(), cell_size[0] * cell_size[1] * cell_size[2]);
  double const audit_seconds = amrex::second() - audit_start;
  double phase_seconds[6]{
      fluid_seconds,    fragment_seconds,
      exchange_seconds, audit_start - assembly_start - write_seconds,
      audit_seconds,    write_seconds};
  MPI_Allreduce(MPI_IN_PLACE, phase_seconds, 6, MPI_DOUBLE, MPI_MAX,
                amrex::ParallelDescriptor::Communicator());
  amrex::Print() << "PREPROCESS reflected transport rank-max seconds: fluid="
                 << phase_seconds[0] << " fragments=" << phase_seconds[1]
                 << " exchange=" << phase_seconds[2]
                 << " assembly=" << phase_seconds[3]
                 << " audit=" << phase_seconds[4]
                 << " write=" << phase_seconds[5] << '\n';
  amrex::ParallelDescriptor::Barrier();
}

} // namespace lbm3d::preprocess
