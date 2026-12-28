#include <GridQuery.H>
#include <FixedLevelClock.H>
#include "GridMappingPlan.H"
#include "SurfacePlan.H"
#include <array>
#include <ArchiveCollectives.H>
#include <ArrayCapacity.H>
#include <CasePackage.H>
#include <EbPackage.H>
#include <LBM3D.H>

#include <AMReX.H>
#include <AMReX_BLProfiler.H>
#include <AMReX_BoxList.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <iomanip>
#include <stdexcept>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace lbm3d {
namespace {

void ReportMapping(LoadedCasePackage const& package, int level,
                   amrex::DistributionMapping const& mapping) {
  // The processor map is already available on the I/O rank.
  if (!amrex::ParallelDescriptor::IOProcessor())
    return;
  int const ranks = amrex::ParallelDescriptor::NProcs();
  auto const& boxes = LevelBoxes(package, level);
  struct RankSummary {
    amrex::Long cells = 0;
    int count = 0;
    int first = -1;
  };
  // Prepend in reverse ID order. Store one integer per box, then stream
  // each rank's IDs in ascending order without building text for all ranks.
  std::vector<RankSummary> summary(ranks);
  std::vector<int> next(boxes.size());
  auto const& owners = mapping.ProcessorMap();
  for (int box = static_cast<int>(boxes.size()) - 1; box >= 0; --box) {
    auto& row = summary[owners[box]];
    next[box] = row.first;
    row.first = box;
    ++row.count;
    row.cells += boxes[box].numPts();
  }
  for (int rank = 0; rank < ranks; ++rank) {
    auto const& row = summary[rank];
    amrex::Print out;
    out << "CASE_MAPPING ";
    if (level > 0)
      out << "level=" << level << ' ';
    out << "rank=" << rank << " boxes=" << row.count << " cells=" << row.cells
        << " box_ids=";
    for (int box = row.first; box != -1; box = next[box]) {
      if (box != row.first)
        out << ',';
      out << box;
    }
    out << '\n';
  }
}

struct Link {
  int peer;
  double weight;
};

struct LocalityData {
  std::vector<EbBlockWork> work;
  std::vector<Link> links;
  std::vector<std::size_t> begin;
};

amrex::Vector<double> Costs(std::string const& directory,
                            LoadedCasePackage const& package, int level,
                            amrex::Vector<double> const& weights,
                            LocalityData* locality = nullptr) {
  auto const& boxes = LevelBoxes(package, level);
  amrex::Vector<double> cost(boxes.size());
  amrex::BoxArray covered;
  if (weights[0] != 0 && level + 1 < LevelCount(package))
    covered = amrex::coarsen(LevelBoxes(package, level + 1), 2);
  bool const eb = package.has_surfels && level == package.surfel_level;
  if (locality) {
    if (eb)
      locality->work.resize(boxes.size());
    locality->begin.resize(boxes.size() + 1);
  }
  // The shifted interior is already covered by the source box. Only
  // its adjacent layer can contribute exposed faces, even for a clipped hit.
  grid::Hits neighbors, faces, overlaps;
  auto exposed = [&](amrex::Box const& source, amrex::Box const& candidate,
                     int d, int sign) {
    auto const layer =
        sign < 0 ? amrex::adjCellLo(source, d) : amrex::adjCellHi(source, d);
    // A face introduced by clipping can still lie inside the same child.
    if (candidate.contains(layer))
      return amrex::Long{0};
    auto count = layer.numPts();
    // The layer faces back into the parent, so all its hits are in faces.
    // Bound the scan for fragmented coverage. A regular 2:1 layout with
    // equal block sizes touches at most two children plus two halos per axis.
    constexpr std::size_t max_scan = 4 * 4 * 4;
    if (faces.size() > max_scan) {
      grid::Intersections(covered, layer, overlaps);
      for (auto const& overlap : overlaps)
        count -= overlap.second.numPts();
    } else {
      for (auto const& hit : faces) {
        auto const part = layer & hit.second;
        if (part.ok())
          count -= part.numPts();
      }
    }
    return count;
  };
  for (int b = 0; b < boxes.size(); ++b) {
    auto const box = boxes[b];
    // One halo supplies the six axial faces and the full locality graph.
    // Keep AMReX traversal order for the floating-point cut scores.
    if (locality || (level > 0 && weights[0] != 0))
      grid::Neighbors(boxes, b, 1, neighbors);
    if (locality) {
      for (auto const& [j, region] : neighbors)
        if (eb ? j != b : j > b)
          locality->links.push_back({j, double(region.numPts())});
      locality->begin[b + 1] = locality->links.size();
    }
    if (weights[0] == 0 || (level == 0 && covered.empty())) {
      cost[b] = box.numPts();
      continue;
    }
    // One envelope contains all six shifted boxes. Clip each hit before
    // testing its exposed face, including hits that span parent boxes.
    if (!covered.empty())
      grid::Intersections(covered, amrex::grow(box, 1), faces);
    amrex::Long interface_cells = 0;
    // Number of exposed cell faces at either side of a refinement interface.
    for (int d = 0; d < 3; ++d)
      for (int sign : {-1, 1}) {
        if (level > 0) {
          auto const layer =
              sign < 0 ? amrex::adjCellLo(box, d) : amrex::adjCellHi(box, d);
          interface_cells += layer.numPts();
          for (auto const& hit : neighbors) {
            auto const part = layer & hit.second;
            if (part.ok())
              interface_cells -= part.numPts();
          }
        }
        if (covered.empty())
          continue;
        auto const shifted = amrex::shift(box, d, sign);
        for (auto const& hit : faces) {
          auto const part = shifted & hit.second;
          if (part.ok())
            interface_cells += exposed(part, hit.second, d, -sign);
        }
      }
    cost[b] = box.numPts() + weights[0] * interface_cells;
  }
  if (level == 0) {
    auto const& sponge = package.sponge_layout;
    sponge.ForEachPatch([&](int patch, int parent) {
      cost[parent] += weights[1] * sponge.boxes[patch].numPts();
    });
  }
  if (eb) {
    ReadEbWork(directory, package, [&](int box, EbBlockWork work) {
      if (locality)
        locality->work[box] = work;
      cost[box] += weights[2] * work.sources + weights[3] * work.arrivals;
    });
  }
  for (double value : cost) {
    if (!std::isfinite(value) || value <= 0)
      throw std::runtime_error("Invalid block cost. Check mapping_weights.");
  }
  return cost;
}

using amrex::DistributionMapping;

// Only the I/O rank evaluates SFC cuts. Loads and edges are geometric
// estimates, not fitted to timings or to a particular device topology.
amrex::Vector<int> LocalityMapping(std::string const& directory,
                                   LoadedCasePackage const& package, int level,
                                   PartitionOptions const& options,
                                   DistributionMapping const& parent,
                                   SurfaceHints& placement) {
  auto const& boxes = LevelBoxes(package, level);
  int const ranks = amrex::ParallelDescriptor::NProcs();
  bool const eb = package.has_surfels && level == package.surfel_level;
  if (ranks == 1) {
    // Every cut has the same owner. Validate the same inputs in order,
    // releasing each temporary before reading the next placement hint.
    Costs(directory, package, level, options.weights);
    if (level == 0)
      SurfacePlacement(package);
    if (eb && !ReadEbRoutes(directory, boxes.size()).empty())
      ReadEbSamples(directory, level, boxes.size());
    return amrex::Vector<int>(boxes.size(), 0);
  }
  LocalityData data;
  auto costs = Costs(directory, package, level, options.weights, &data);
  auto& [work, links, begin] = data;
  amrex::Vector<amrex::Long> cells(boxes.size());
  using Load = std::array<double, 5>;
  std::vector<Load> demand(boxes.size());
  // Evaluated once, inside the root's collective error boundary.
  if (level == 0)
    placement = SurfacePlacement(package);
  std::vector<PlacementHint> hints;
  if (!placement.empty())
    hints = std::move(placement.at(level));
  grid::Hits hits;
  for (int i = 0; i < boxes.size(); ++i) {
    cells[i] = boxes[i].numPts();
    demand[i] = {double(cells[i]), costs[i], eb ? double(work[i].sources) : 0.,
                 eb ? double(work[i].arrivals) : 0.,
                 double(amrex::grow(boxes[i], LBM3D::nghost).numPts())};
    if (level) {
      grid::ParentOverlaps(LevelBoxes(package, level - 1), boxes[i], 2, hits);
      for (auto const& [j, overlap] : hits)
        hints.push_back({i, parent[j], double(overlap.numPts())});
    }
  }

  std::vector<EbBlockWork>().swap(work);
  Load limit{};
  amrex::Vector<int> best;
  std::vector<Load> load(ranks);
  auto measure = [&](auto const& owner) {
    std::fill(load.begin(), load.end(), Load{});
    Load peak{};
    for (int i = 0; i < boxes.size(); ++i)
      for (int k = 0; k < int(peak.size()); ++k) {
        auto& total = load[owner[i]][k];
        total += demand[i][k];
        peak[k] = std::max(peak[k], total);
      }
    return peak;
  };
  double best_cut = std::numeric_limits<double>::infinity();
  std::vector<double> score;
  auto consider = [&](amrex::BoxArray const& order, auto const& weights) {
    DistributionMapping buckets;
    buckets.SFCProcessorMap(order, weights, ranks, false);
    auto const& owner = buckets.ProcessorMap();
    auto peak = measure(owner);
    if (best.empty())
      limit = peak;
    for (int k = 0; k < int(peak.size()); ++k)
      if (peak[k] > limit[k])
        return;

    // A cyclic relabeling leaves the partition intact. Accumulate all
    // shifts in one pass without a dense rank-by-rank matrix.
    double cut = 0;
    amrex::Long offset = 0;
    if (!hints.empty()) {
      score.assign(ranks, 0.);
      for (auto const& h : hints) {
        int shift = h.rank - owner[h.box];
        score[shift < 0 ? shift + ranks : shift] += h.rows;
        cut += h.rows;
      }
      auto match = std::max_element(score.begin(), score.end());
      cut -= *match;
      offset = match - score.begin();
    }
    for (int i = 0; i < boxes.size(); ++i)
      for (auto k = begin[i]; k < begin[i + 1]; ++k)
        if (i < links[k].peer && owner[i] != owner[links[k].peer])
          cut += links[k].weight;
    if (cut < best_cut) {
      best_cut = cut;
      best = owner;
      if (offset)
        for (auto& r : best)
          r = int((r + offset) % ranks);
    }
  };
  amrex::Vector<amrex::Long> weighted;
  if (eb) {
    weighted = DistributionMapping::ConvertCostRealToLong(costs);
    // After converting the SFC weights, reuse the original cost
    // buffer for one density per box shared by all incident edges.
    auto& density = costs;
    for (int i = 0; i < boxes.size(); ++i)
      density[i] = (demand[i][2] + demand[i][3]) / cells[i];
    for (int i = 0; i < boxes.size(); ++i)
      for (auto k = begin[i]; k < begin[i + 1]; ++k)
        links[k].weight *= 1. + .5 * (density[i] + density[links[k].peer]);
  }
  amrex::Vector<double>().swap(costs);
  consider(boxes, cells);
  if (eb)
    consider(boxes, weighted);
  std::array<int, 3> axes{0, 1, 2};
  while (std::next_permutation(axes.begin(), axes.end())) {
    amrex::Vector<amrex::Box> reordered;
    reordered.reserve(boxes.size());
    for (int i = 0; i < boxes.size(); ++i) {
      auto box = boxes[i];
      amrex::IntVect lo, hi;
      for (int d = 0; d < 3; ++d) {
        lo[d] = box.smallEnd(axes[d]);
        hi[d] = box.bigEnd(axes[d]);
      }
      reordered.emplace_back(lo, hi);
    }
    amrex::BoxArray order{amrex::BoxList(std::move(reordered))};
    consider(order, cells);
    if (eb)
      consider(order, weighted);
  }

  if (!eb)
    return best;
  amrex::Vector<amrex::Long>().swap(cells);
  amrex::Vector<amrex::Long>().swap(weighted);
  // First reproduce the geometric plan, then refine actual AA cuts when
  // present. Both passes enforce the same five reference capacities.
  measure(best);
  score.assign(ranks, 0.);
  std::vector<double> routed(ranks);
  std::vector<int> touched;
  std::sort(hints.begin(), hints.end(), [](auto const& a, auto const& b) {
    return std::tie(a.box, a.rank) < std::tie(b.box, b.rank);
  });
  using Graph = std::vector<std::vector<Link>>;
  auto sweep = [&](Graph const& routes,
                   std::vector<EbSampleGroup> const& groups) {
    std::vector<std::vector<std::size_t>> incident;
    std::vector<double> sampled;
    std::vector<unsigned> seen;
    unsigned visit = 0;
    if (!groups.empty()) {
      incident.resize(boxes.size());
      for (std::size_t j = 0; j < groups.size(); ++j)
        for (int id : groups[j].ids)
          incident[id].push_back(j);
      sampled.resize(ranks);
      seen.resize(ranks);
    }
    auto hint = hints.begin();
    for (int i = 0; i < boxes.size(); ++i) {
      auto add = [&](int r, double weight) {
        if (!score[r])
          touched.push_back(r);
        score[r] += weight;
      };
      for (; hint != hints.end() && hint->box == i; ++hint)
        add(hint->rank, hint->rows);
      for (auto k = begin[i]; k < begin[i + 1]; ++k)
        add(best[links[k].peer], links[k].weight);
      if (!routes.empty())
        for (auto const& edge : routes[i]) {
          int r = best[edge.peer];
          routed[r] += edge.weight;
          add(r, edge.weight);
        }
      // A rank already present among the other pins saves exactly one send,
      // regardless of how many of its boxes request this population.
      if (!groups.empty())
        for (auto j : incident[i]) {
          // Each pin revisits the group with a potentially changed mapping.
          if (++visit == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            ++visit;
          }
          auto const& group = groups[j];
          double weight = .5 * (double(group.even) + group.odd);
          for (int id : group.ids) {
            int r = best[id];
            if (id == i || seen[r] == visit)
              continue;
            seen[r] = visit;
            sampled[r] += weight;
            add(r, weight);
          }
        }
      int const from = best[i];
      int to = from;
      if (load[from][0] > demand[i][0])
        for (int r : touched) {
          bool const reject =
              groups.empty()
                  ? (!routes.empty() && routed[r] <= routed[from])
                  : (sampled[r] <= sampled[from] || routed[r] < routed[from]);
          if (reject || score[r] <= score[from] || score[r] < score[to] ||
              (score[r] == score[to] && r > to))
            continue;
          bool fits = true;
          for (int k = 0; k < int(limit.size()); ++k)
            fits &= load[r][k] + demand[i][k] <= limit[k];
          if (fits)
            to = r;
        }
      if (to != from) {
        best[i] = to;
        for (int k = 0; k < int(limit.size()); ++k) {
          load[from][k] -= demand[i][k];
          load[to][k] += demand[i][k];
        }
      }
      for (int r : touched) {
        score[r] = routed[r] = 0;
        if (!groups.empty())
          sampled[r] = 0;
      }
      touched.clear();
    }
  };
  sweep({}, {});
  auto pairs = ReadEbRoutes(directory, boxes.size());
  if (!pairs.empty()) {
    std::vector<std::vector<Link>> routes(boxes.size());
    for (auto const& edge : pairs) {
      // Mean FP64 sends per fine step. Direction is immaterial to cut size.
      double weight = .5 * (double(edge.even) + edge.odd);
      routes[edge.a].push_back({edge.b, weight});
      routes[edge.b].push_back({edge.a, weight});
    }
    std::vector<EbRoutePair>().swap(pairs);
    sweep(routes, {});
    auto const groups = ReadEbSamples(directory, level, boxes.size());
    if (!groups.empty())
      sweep(routes, groups);
  }
  return best;
}

// Partition without collective rank sorting. Only the I/O rank holds the
// per-box costs and AMReX partitioner's temporary storage.
amrex::Vector<int> AssignBoxes(std::string const& directory,
                               LoadedCasePackage const& package, int level,
                               PartitionOptions const& options,
                               DistributionMapping const& rank_order) {
  auto const& boxes = LevelBoxes(package, level);
  int const ranks = amrex::ParallelDescriptor::NProcs();
  auto const costs = DistributionMapping::ConvertCostRealToLong(
      Costs(directory, package, level, options.weights));
  DistributionMapping buckets;
  bool const sfc = options.mode == "weighted_sfc";
  if (sfc) {
    buckets.SFCProcessorMap(boxes, costs, ranks, false);
  } else {
    buckets.KnapSackProcessorMap(costs, ranks, nullptr, true,
                                 std::numeric_limits<int>::max(), false);
  }

  auto owners = buckets.ProcessorMap();
  // Multilevel SFC keeps the same rank order across refinement interfaces.
  if (sfc && LevelCount(package) > 1)
    return owners;

  // AMReX uses input order for small knapsacks, including SFC's fallback.
  bool const knapsack =
      !sfc ||
      boxes.size() < amrex::Long(ranks) * DistributionMapping::SFC_Threshold();
  if (knapsack && boxes.size() <= ranks) {
    for (int& owner : owners)
      owner = rank_order[owner];
    return owners;
  }

  // One bucket per rank. Use the same integer costs and stable weight order
  // as AMReX, then place the heaviest bucket on the least occupied rank.
  amrex::Vector<amrex::Long> totals(ranks, 0);
  for (int box = 0; box < boxes.size(); ++box)
    totals[owners[box]] += costs[box];
  DistributionMapping weight_order;
  weight_order.RoundRobinProcessorMap(totals, ranks, false);
  for (int& owner : owners)
    owner = rank_order[weight_order[owner]];
  return owners;
}

DistributionMapping WeightedMapping(std::string const& directory,
                                    LoadedCasePackage const& package, int level,
                                    PartitionOptions const& options,
                                    DistributionMapping const& parent,
                                    SurfaceHints& placement) {
  namespace mpi = amrex::ParallelDescriptor;
  auto const& boxes = LevelBoxes(package, level);
  if (boxes.size() >= std::numeric_limits<int>::max())
    throw std::runtime_error(
        "Too many boxes for weighted mapping. Increase the block size.");

  DistributionMapping rank_order;
  if (options.mode == "weighted_knapsack" ||
      (options.mode == "weighted_sfc" && LevelCount(package) == 1)) {
    // This AMReX call collectively orders ranks by existing FAB memory.
    rank_order.RoundRobinProcessorMap(mpi::NProcs(), mpi::NProcs());
  }

  amrex::Vector<int> owners;
  int const root = mpi::IOProcessorNumber();
  std::string error;
  if (mpi::IOProcessor()) {
    try {
      if (options.mode == "locality_sfc")
        owners = LocalityMapping(directory, package, level, options, parent,
                                 placement);
      else
        owners = AssignBoxes(directory, package, level, options, rank_order);
    } catch (std::exception const& e) {
      error = e.what();
    }
  }
  auto const message = case_io::FailureMessage(root, error);
  if (!message.empty())
    throw std::runtime_error(message);
  if (!mpi::IOProcessor())
    owners.resize(boxes.size());
  mpi::Bcast(owners.data(), owners.size(), root);
  return DistributionMapping(std::move(owners));
}
} // namespace

PartitionOptions ReadPartitionOptions() {
  // The weighted partitioner assigns one bucket per MPI rank.
  int node_size = 0;
  amrex::ParmParse("DistributionMapping").query("node_size", node_size);
  if (node_size != 0)
    throw std::invalid_argument(
        "Node grouping is unsupported. Remove DistributionMapping.node_size "
        "or set DistributionMapping.node_size=0.");

  PartitionOptions options;
  amrex::ParmParse("package").query("mapping_detail", options.report_details);
  amrex::ParmParse pp("lbm3d");
  if (pp.query("population_budget_mib", options.population_budget_mib) &&
      options.population_budget_mib <= 0)
    throw std::invalid_argument("run.population_budget_mib must be positive.");
  pp.query("mapping", options.mode);
  if (options.mode == "automatic") {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !pp.contains("mapping_weights"),
        "mapping_weights requires a weighted mapping.");
  } else {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        options.mode == "weighted_sfc" || options.mode == "locality_sfc" ||
            options.mode == "weighted_knapsack",
        "Invalid lbm3d.mapping. Select automatic, "
        "weighted_sfc, locality_sfc or weighted_knapsack.");
    pp.queryarr("mapping_weights", options.weights);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        options.weights.size() == 4 &&
            std::all_of(options.weights.begin(), options.weights.end(),
                        [](double x) { return std::isfinite(x) && x >= 0; }),
        "mapping_weights requires four finite nonnegative costs for interface, "
        "sponge, sources, arrivals.");
  }
  return options;
}

std::size_t GridMappingPlan::PopulationBytes(amrex::Box const& box) {
  return ArrayCapacity::Bytes(amrex::grow(box, LBM3D::nghost).numPts(),
                              sizeof(Population) * d3q19::ndir);
}

std::size_t GridMappingPlan::InitialMacroBytes(amrex::Long valid_cells) {
  return ArrayCapacity::Bytes(valid_cells, 4 * sizeof(amrex::Real));
}

amrex::DistributionMapping
GridMappingPlan::SelectLevel(std::string const& directory,
                             LoadedCasePackage const& package, int level) {
  auto const& options = m_options;
  BL_PROFILE("LBM.SelectLevelMapping");
  auto const& boxes = LevelBoxes(package, level);
  auto const& mode = options.mode;
  amrex::Print() << "CASE PACKAGE "
                 << (level == 0 ? "mapping="
                                : "level" + std::to_string(level) + "_mapping=")
                 << mode << "\n";
  amrex::DistributionMapping mapping;
  if (mode == "automatic") {
    mapping = amrex::DistributionMapping(boxes);
  } else {
    mapping =
        WeightedMapping(directory, package, level, options, m_parent, m_hints);
    if (mode == "locality_sfc" && amrex::ParallelDescriptor::IOProcessor())
      m_parent = mapping;
  }
  if (options.population_budget_mib || options.estimate_storage) {
    // Use the actual processor map. No cost or memory table is replicated.
    namespace mpi = amrex::ParallelDescriptor;
    amrex::Long const limit = options.population_budget_mib
                                  ? amrex::Long(options.population_budget_mib)
                                        << 20
                                  : std::numeric_limits<amrex::Long>::max();
    auto& [exceeded, failed_level] = m_limit_failure;
    bool const last_level = level + 1 == LevelCount(package);
    if (mpi::IOProcessor() && exceeded < 0) {
      m_rank_bytes.resize(mpi::NProcs(), 0);
      amrex::Vector<amrex::Long> valid(mpi::NProcs(), 0);
      for (int b = 0; b < boxes.size(); ++b) {
        auto& used = m_rank_bytes[mapping[b]];
        auto const bytes = PopulationBytes(boxes[b]);
        if (bytes > std::size_t(limit - used)) {
          exceeded = mapping[b];
          failed_level = level;
          break;
        }
        used += static_cast<amrex::Long>(bytes);
        valid[mapping[b]] += boxes[b].numPts();
      }
      if (options.report_resources)
        m_rank_updates.resize(mpi::NProcs(), 0);
      // Each initial macro field is released before the next level is read.
      for (int rank = 0; exceeded < 0 && rank < mpi::NProcs(); ++rank) {
        auto const bytes = InitialMacroBytes(valid[rank]);
        if (bytes > m_peak_macro_bytes) {
          m_peak_macro_bytes = bytes;
          m_peak_macro_rank = rank;
          m_peak_macro_level = level;
        }
        if (options.report_resources) {
          // The fixed hierarchy advances covered parent cells too.
          m_rank_updates[rank] +=
              std::ldexp(static_cast<long double>(valid[rank]), level);
          amrex::Print() << "LBM_LAYOUT level=" << level << " rank=" << rank
                         << " valid_cells=" << valid[rank]
                         << " substeps=" << detail::Substeps(level)
                         << " cumulative_aa_bytes=" << m_rank_bytes[rank]
                         << " cumulative_cell_updates=" << std::setprecision(20)
                         << m_rank_updates[rank] << '\n';
        }
      }
      if (options.report_resources && exceeded < 0 && last_level) {
        auto const peak =
            std::max_element(m_rank_updates.begin(), m_rank_updates.end());
        auto const total =
            std::accumulate(m_rank_updates.begin(), m_rank_updates.end(), 0.0L);
        amrex::Print() << "LBM_LOAD peak_rank="
                       << std::distance(m_rank_updates.begin(), peak)
                       << " idle_ranks="
                       << std::count(m_rank_updates.begin(),
                                     m_rank_updates.end(), 0.0L)
                       << " cell_updates_max_over_mean="
                       << *peak * mpi::NProcs() / total << " aa_max_over_mean="
                       << static_cast<long double>(*std::max_element(
                              m_rank_bytes.begin(), m_rank_bytes.end())) *
                              mpi::NProcs() /
                              std::accumulate(m_rank_bytes.begin(),
                                              m_rank_bytes.end(), 0.0L)
                       << '\n';
      }
    }
    // Enforce a configured budget immediately. For estimates alone all
    // ranks finish mapping, then agree once before any field allocation.
    if (options.population_budget_mib || last_level) {
      if (mpi::NProcs() > 1)
        mpi::Bcast(m_limit_failure.data(), 2, mpi::IOProcessorNumber());
      if (exceeded >= 0) {
        auto const where = " on rank " + std::to_string(exceeded) +
                           " through level " + std::to_string(failed_level);
        if (!options.population_budget_mib)
          throw std::overflow_error(
              "AA storage estimate overflows the byte counter" + where + ".");
        throw std::runtime_error(
            "AA population budget exceeded" + where + " (limit " +
            std::to_string(options.population_budget_mib) +
            " MiB including ghosts). Use more ranks, change the partition or "
            "increase run.population_budget_mib if memory permits.");
      }
    }
    if (options.population_budget_mib && mpi::IOProcessor() && last_level)
      amrex::Print() << "CASE_MAPPING_MEMORY max_population_bytes="
                     << *std::max_element(m_rank_bytes.begin(),
                                          m_rank_bytes.end())
                     << " budget_bytes=" << limit << '\n';
  }
  if (options.report_details) {
    ReportMapping(package, level, mapping);
  }
  return mapping;
}

std::string GridMappingPlan::StorageSummary(bool restarting) const {
  if (m_rank_bytes.empty())
    return {};
  auto const peak = std::max_element(m_rank_bytes.begin(), m_rank_bytes.end());
  std::ostringstream out;
  out << "# storage max_population_bytes=" << *peak
      << " population_rank=" << std::distance(m_rank_bytes.begin(), peak)
      << " includes_ghost=1 initial_macro_host_bytes="
      << (restarting ? 0 : m_peak_macro_bytes);
  if (!restarting)
    out << " macro_rank=" << m_peak_macro_rank
        << " macro_level=" << m_peak_macro_level;
  out << " excludes=halo,interface,geometry,models,diagnostics,io,arena_"
         "reserve";
  return out.str();
}

} // namespace lbm3d
