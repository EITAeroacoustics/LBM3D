#include "FwhFit.H"
#include "FwhPreflight.H"
#include "DistributedRecords.H"
#include "FwhTopology.H"
#include <FwhStencil.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_ParallelDescriptor.H>
#include <iomanip>
#include <sstream>
#include <map>
#include <set>
#include <climits>

namespace lbm3d::preprocess::fwh {
using namespace amrex;
namespace mpi = ParallelDescriptor;
using Shape = input::FwhShape;
void RecordSolid(Mask& mask, std::vector<SurfelBoxData> const& fluid) {
  // BuildEbGeometry omits regular cells and explicitly lists both cut and solid
  // cells.
  for (auto const& block : fluid)
    for (auto const& cell : block.fluid_cells)
      mask.push_back(cell.cell);
  std::sort(mask.begin(), mask.end());
}

namespace {
std::string Coordinates(Point const& p) {
  std::ostringstream s;
  s << std::setprecision(17) << '(' << p[0] << ',' << p[1] << ',' << p[2]
    << ')';
  return s.str();
}
std::string Patch(input::FwhSurface const& spec, int patch) {
  if (spec.shape == Shape::Box)
    return std::string(1, "xyz"[patch / 2]) + (patch % 2 ? "_max" : "_min");
  if (spec.shape == Shape::Cylinder)
    return patch == 0 ? "side" : patch == 1 ? "cap_min" : "cap_max";
  return "surface";
}
struct Failure {
  Id id = std::numeric_limits<Id>::max();
  Long count = 0;
  std::string detail;
  int patch = -1, required_level = -1;
  IntVect required;
  void Add(Facet const& face, IntVect const& cell, int level = -1) {
    ++count;
    if (face.id >= id)
      return;
    id = face.id;
    patch = face.patch;
    required = cell;
    required_level = level < 0 ? face.level : level;
    std::ostringstream out;
    out << " surfel_id=" << id << " centroid=" << Coordinates(face.centroid)
        << " required_cell=" << cell;
    detail = out.str();
  }
  void Check(Surface const& s, std::string const& reason,
             InitialGrid const& grid) {
    mpi::ReduceLongSum(count);
    if (!count)
      return;
    Id first = id;
    BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &first, 1, MPI_INT64_T, MPI_MIN,
                                 mpi::Communicator()));
    if (id == first) {
      auto const& g = grid.Geom(required_level);
      Point center;
      for (int d = 0; d < 3; ++d)
        center[d] = g.ProbLo(d) +
                    (required[d] - g.Domain().smallEnd(d) + .5) * g.CellSize(d);
      int actual = -1;
      for (int l = grid.finestLevel(); l >= 0; --l) {
        auto const& candidate = grid.Geom(l);
        IntVect cell;
        for (int d = 0; d < 3; ++d)
          cell[d] =
              candidate.Domain().smallEnd(d) +
              static_cast<int>(std::floor((center[d] - candidate.ProbLo(d)) /
                                          candidate.CellSize(d)));
        if (grid.boxArray(l).contains(cell)) {
          actual = l;
          break;
        }
      }
      detail += " patch=" + Patch(s.request, patch) +
                " center=" + Coordinates(center) +
                " actual_level=" + std::to_string(actual);
    }
    CheckCollectively(
        s, id == first ? reason + " count=" + std::to_string(count) + detail +
                             " requested=" + Coordinates(s.requested.lower) +
                             Coordinates(s.requested.upper) +
                             " actual=" + Coordinates(s.actual.lower) +
                             Coordinates(s.actual.upper) +
                             " shift=" + Coordinates(s.shift.lower) +
                             Coordinates(s.shift.upper)
                       : "");
  }
};
using Cells = std::map<std::array<int, 3>, std::size_t>;
void CheckSolids(Surface const& s, InitialGrid const& grid, Mask const& mask,
                 Cells const& queries, int level) {
  auto const& boxes = grid.boxArray(level);
  auto const& mapping = grid.DistributionMap(level);
  using Buffers = std::vector<std::vector<char>>;
  Buffers requests(mpi::NProcs()), replies(mpi::NProcs());
  Failure wall;
  for (auto const& [key, i] : queries) {
    IntVect const cell(key);
    auto const hit = boxes.intersections(Box(cell, cell), true, 0);
    int const rank = mapping[hit.front().first];
    if (rank == mpi::MyProc()) {
      if (std::binary_search(mask.begin(), mask.end(), key))
        wall.Add(s.facets[i], cell, level);
    } else
      AppendRecord(requests[rank], key);
  }
  auto const incoming = ExchangeByteChunks(std::move(requests));
  for (int rank = 0; rank < mpi::NProcs(); ++rank) {
    auto cursor = incoming.offsets[rank], end = incoming.offsets[rank + 1];
    while (cursor < end) {
      auto const key =
          ReadRecord<std::array<int, 3>>(incoming.bytes, cursor, end);
      if (std::binary_search(mask.begin(), mask.end(), key))
        AppendRecord(replies[rank], key);
    }
  }
  auto const bad = ExchangeByteChunks(std::move(replies));
  for (std::size_t cursor = 0; cursor < bad.bytes.size();) {
    auto const key =
        ReadRecord<std::array<int, 3>>(bad.bytes, cursor, bad.bytes.size());
    wall.Add(s.facets[queries.at(key)], IntVect(key), level);
  }
  wall.Check(s, "FWH_SOLID_OR_CUT", grid);
}

void Validate(Surface& s, InitialGrid const& grid,
              SpongeDefinition const& sponge, Masks const& masks,
              std::ostream& report) {
  int const l = s.level;
  std::vector<BoxArray> covered(grid.finestLevel() + 1);
  std::vector<Cells> queries(covered.size());
  for (int k = 0; k < grid.finestLevel(); ++k)
    covered[k] = coarsen(grid.boxArray(k + 1), 2);
  int highest = 0;
  std::vector<IntVect> lower(covered.size(), IntVect(INT_MAX)),
      upper(covered.size(), IntVect(INT_MIN));
  Failure support, absorbing;
  double areas[6]{}, max_condition = 0, max_l1 = 0;
  Long mixed = 0;
  s.base = grid.finestLevel();
  std::string error;
  for (std::size_t i = 0; i < s.facets.size(); ++i) {
    auto& f = s.facets[i];
    int owner = f.level;
    try {
      areas[f.patch] += f.area;
      auto& st = f.stencil;
      st = MakeFwhStencil(f.centroid, grid.Geom(owner));
      int low = owner, high = owner;
      for (int j = 0; j < st.count; ++j) {
        auto& src = st.sources[j];
        src.level = owner;
        if (!grid.Geom(owner).Domain().contains(src.cell))
          support.Add(f, src.cell);
        else if (!grid.boxArray(owner).contains(src.cell))
          low = owner - 1;
        else if (!covered[owner].empty() && covered[owner].contains(src.cell))
          high = owner + 1;
      }
      if (high - low > 1 || low < 0)
        throw std::invalid_argument("unsupported WLS levels");
      if (low != high) {
        st = Fit(f.centroid, low, grid, covered);
        ++mixed;
      }
      if (!masks.empty())
        queries[owner].emplace(
            std::array<int, 3>{f.cell[0], f.cell[1], f.cell[2]}, i);
      double l1 = 0;
      for (int j = 0; j < st.count; ++j) {
        auto const& src = st.sources[j];
        int k = src.level;
        auto const& cell = src.cell;
        s.base = std::min(s.base, k);
        highest = std::max(highest, k);
        l1 += std::abs(src.weight);
        if (!masks.empty())
          queries[k].emplace(std::array<int, 3>{cell[0], cell[1], cell[2]}, i);
        if (!k)
          for (auto const& region : sponge.regions)
            if (region.cells.contains(cell))
              absorbing.Add(f, cell, k);
        for (int d = 0; d < 3; ++d) {
          lower[k][d] = std::min(lower[k][d], cell[d]);
          upper[k][d] = std::max(upper[k][d], cell[d]);
        }
      }
      max_condition = std::max(max_condition, st.condition);
      max_l1 = std::max(max_l1, l1);
    } catch (std::exception const& e) {
      error = std::string(e.what()) + " surfel=" + std::to_string(f.id) +
              " centroid=" + Coordinates(f.centroid);
      break;
    }
  }
  CheckCollectively(s, error);
  support.Check(s, "FWH_SUPPORT_LEVEL", grid);
  absorbing.Check(s, "FWH_SUPPORT_SPONGE", grid);
  if (!masks.empty())
    for (int k = 0; k <= grid.finestLevel(); ++k)
      CheckSolids(s, grid, masks.at(k), queries[k], k);
  mpi::ReduceIntMin(s.base);
  mpi::ReduceLongSum(mixed);
  mpi::ReduceRealMax(max_condition);
  mpi::ReduceRealMax(max_l1);
  ValidateTopology(s);
  mpi::ReduceRealSum(areas, 6);
  mpi::ReduceIntMax(highest);
  report << std::setprecision(17) << "# FWH surface=" << s.request.name
         << " level=" << l << " surfels=" << s.global_count
         << " area=" << s.global_area
         << " requested=" << Coordinates(s.requested.lower)
         << Coordinates(s.requested.upper)
         << " actual=" << Coordinates(s.actual.lower)
         << Coordinates(s.actual.upper)
         << " shift=" << Coordinates(s.shift.lower)
         << Coordinates(s.shift.upper) << " patch_areas=";
  for (double area : areas)
    report << area << ',';
  report << " base_level=" << s.base << " wls8=" << mixed
         << " max_condition_frobenius=" << max_condition
         << " max_weight_l1=" << max_l1 << " support_level_max=" << highest;
  for (int k = s.base; k <= highest; ++k) {
    mpi::ReduceIntMin(lower[k].getVect(), 3);
    mpi::ReduceIntMax(upper[k].getVect(), 3);
    if (lower[k][0] != INT_MAX)
      report << " support_L" << k << "=" << lower[k] << upper[k];
  }
}
} // namespace
Surface Resolve(input::FwhSurface const& spec, InitialGrid const& grid,
                SpongeDefinition const& sponge, Masks const& masks,
                std::ostream& report) {
  auto s = Composite(spec, grid);
  Validate(s, grid, sponge, masks, report);
  return s;
}
} // namespace lbm3d::preprocess::fwh
