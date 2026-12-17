#include "FwhPlan.H"
#include "OutputMask.H"
#include <FwhStencil.H>
#include <LBM3D.H>
#include <AMReX_FabArrayBase.H>
#include <AMReX_Print.H>
#include <algorithm>
#include <cmath>
#include <climits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

namespace lbm3d::fwh {
namespace mpi = amrex::ParallelDescriptor;
namespace {
using Cell = std::array<int, 4>;
using Groups = std::vector<int>;
using Needs = std::map<Cell, Groups>;
using Peers = std::map<int, Needs>;
using Index = amrex::Long;
amrex::IntVect Position(Cell const& key) {
  return amrex::IntVect(key[1], key[2], key[3]);
}
void Require(bool ok, std::string const& reason) {
  if (!ok)
    amrex::Abort("FW-H: " + reason);
}
template <typename T>
void Upload(std::vector<T> const& host, amrex::Gpu::DeviceVector<T>& device) {
  device.resize(host.size());
  if (!host.empty())
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, host.begin(), host.end(),
                     device.begin());
}
// One startup exchange of sparse subscriptions. The only dense MPI metadata
// is one count per rank. Requests carry neither stencil weights nor face data.
Peers Subscribe(Peers const& need, int tag) {
  using Record = std::array<int, 5>;
  static_assert(sizeof(Record) == 5 * sizeof(int));
  std::map<int, std::vector<Record>> send, receive;
  std::vector<Index> sizes(mpi::NProcs()), incoming(sizes.size());
  for (auto const& [peer, cells] : need) {
    auto& items = send[peer];
    for (auto const& [key, groups] : cells)
      for (int group : groups)
        items.push_back({key[0], key[1], key[2], key[3], group});
    sizes[peer] = items.size();
  }
  BL_MPI_REQUIRE(MPI_Alltoall(
      sizes.data(), 1, mpi::Mpi_typemap<Index>::type(), incoming.data(), 1,
      mpi::Mpi_typemap<Index>::type(), mpi::Communicator()));
  std::vector<MPI_Request> pending;
  for (int p = 0; p < mpi::NProcs(); ++p)
    if (incoming[p])
      receive[p].resize(incoming[p]);
  for (bool receiving : {true, false}) {
    for (auto& [peer, items] : (receiving ? receive : send)) {
      for (std::size_t pos = 0; pos < items.size();) {
        int n = std::min<std::size_t>(items.size() - pos, 1 << 20);
        auto& request = pending.emplace_back();
        if (receiving)
          BL_MPI_REQUIRE(MPI_Irecv(items[pos].data(), 5 * n, MPI_INT, peer, tag,
                                   mpi::Communicator(), &request));
        else
          BL_MPI_REQUIRE(MPI_Isend(items[pos].data(), 5 * n, MPI_INT, peer, tag,
                                   mpi::Communicator(), &request));
        pos += n;
      }
    }
  }
  for (auto& request : pending)
    BL_MPI_REQUIRE(MPI_Wait(&request, MPI_STATUS_IGNORE));
  Peers result;
  for (auto const& [peer, items] : receive)
    for (auto const& item : items)
      result[peer][{item[0], item[1], item[2], item[3]}].push_back(item[4]);
  return result;
}
// Both ends use this ordering. A bucket is active if any subscribing
// group is due, so overlapping groups never duplicate a cell on the wire.
template <class Visit> void Buckets(Needs const& needs, Visit visit) {
  std::map<Groups, std::vector<Cell>> batches;
  for (auto const& [key, groups] : needs)
    batches[groups].push_back(key);
  for (auto const& [groups, cells] : batches)
    visit(groups, cells);
}

} // namespace
Clock MakeClock(input::FwhGroup const& spec, int level, double dt) {
  Require(level >= 0 && level < 53 && dt > 0 && spec.interval_steps > 0 &&
              std::isfinite(dt * spec.interval_steps),
          "invalid base clock for " + spec.name);
  // L0 bounds are absolute. The stride counts updates of the support level.
  auto convert = [&](std::int64_t step) {
    Require(step >= 0 && step < ((std::int64_t{1} << 53) >> level),
            "unrepresentable L0 window for " + spec.name);
    auto q = step << level;
    Require(std::isfinite((q + 1) * dt) && (q + 1) * dt > q * dt &&
                (!q || q * dt > (q - 1) * dt),
            "indistinguishable FW-H times for " + spec.name);
    return q;
  };
  auto start = convert(spec.start_l0_step);
  auto end = spec.end_l0_step ? convert(*spec.end_l0_step) : INT64_MAX;
  Require(end >= start, "reversed window for " + spec.name);
  return {start, end, spec.interval_steps};
}
Sampling::Sampling(std::string const& directory,
                   LoadedCasePackage const& package,
                   std::vector<amrex::DistributionMapping> const& mappings,
                   OutputMask const& mask, Request const& request)
    : m_levels(LevelCount(package)), m_receive(request.receive) {
  Require(mappings.size() == m_levels.size() && m_receive &&
              !request.groups.empty(),
          "missing receiver, layout or groups");
  Require(!package.has_surfels || mask.Enabled(), "missing EB2 fluid mask");
  auto specs = request.groups;
  std::sort(specs.begin(), specs.end(),
            [](auto const& a, auto const& b) { return a.name < b.name; });
  std::set<std::string> selected, names;
  for (auto const& spec : specs) {
    Require(names.insert(spec.name).second && !spec.surfaces.empty(),
            "duplicate or empty group " + spec.name);
    Group group{spec.name, -1, {}, {}};
    std::int64_t first = 0;
    for (auto const& name : spec.surfaces) {
      auto it =
          std::find_if(package.fwh.begin(), package.fwh.end(),
                       [&](auto const& entry) { return entry.name == name; });
      Require(it != package.fwh.end(),
              "surface " + name + " missing; regenerate the case package");
      Require(selected.insert(name).second, "duplicate surface " + name);
      group.level =
          group.level < 0 ? it->level : std::min(group.level, it->level);
      auto& surface = group.surfaces.emplace_back();
      surface.name = name;
      surface.first = first;
      surface.global_count = it->count;
      surface.points =
          case_io::ReadFwhPoints(directory, package, *it, mappings,
                                 request.configure ? &surface.mesh : nullptr);
      first += it->count;
    }
    group.clock = MakeClock(spec, group.level,
                            LevelGeometry(package, group.level).CellSize(0));
    auto& plan = m_levels[group.level];
    if (!plan) {
      plan = std::make_unique<LevelPlan>();
      plan->mapping = mappings[group.level];
      plan->mappings = mappings;
      plan->boxes = LevelBoxes(package, group.level);
    }
    plan->groups.push_back(std::move(group));
  }
  std::vector<Group*> all;
  for (auto& plan : m_levels)
    if (plan)
      for (auto& group : plan->groups)
        all.push_back(&group);
  std::sort(all.begin(), all.end(),
            [](auto a, auto b) { return a->name < b->name; });
  if (request.configure)
    request.configure(all);
  for (auto& plan : m_levels)
    if (plan)
      plan->Build(package, mask);
  if (request.ready)
    request.ready(all);
  for (auto* group : all)
    for (auto& surface : group->surfaces) {
      surface.mesh = {};
      if (!request.retain_points) {
        m_levels[group->level]->stats.released_bytes +=
            surface.points.capacity() * sizeof(case_io::FwhPoint);
        std::vector<case_io::FwhPoint>().swap(surface.points);
      }
    }
}
Sampling::~Sampling() = default;
Statistics Sampling::Stats(int level) const {
  auto const& plan = m_levels.at(level);
  return plan ? plan->stats : Statistics{};
}
void Sampling::Initialize(std::vector<LBM3D const*> const& levels,
                          bool restarting) {
  Require(levels.size() == m_levels.size(), "invalid initial hierarchy");
  for (int l = 0; l < int(levels.size()); ++l)
    if (auto& plan = m_levels[l]) {
      plan->solvers = levels;
      auto const& solver = *levels[l];
      Require(plan->dt == solver.TimeStep(), "step size differs from package");
      Require(plan->last == -1 &&
                  solver.DistributionState().boxArray() == plan->boxes &&
                  solver.DistributionState().DistributionMap() == plan->mapping,
              "invalid initial ownership");
      Require(restarting || solver.Step() == 0, "nonzero fresh step");
      plan->last = solver.Step();
      if (!restarting)
        plan->Sample(solver, m_receive);
    }
}
void Sampling::Complete(int level, LBM3D const& solver) {
  if (auto& plan = m_levels.at(level)) {
    AMREX_ALWAYS_ASSERT(plan->last >= 0 &&
                        solver.Step() == Index(plan->last) + 1);
    plan->last = solver.Step();
    plan->Sample(solver, m_receive);
  }
}

void LevelPlan::Build(LoadedCasePackage const& package,
                      OutputMask const& mask) {
  auto const started = amrex::second();
  tag = mpi::SeqNum();
  int const level = groups.front().level, rank = mpi::MyProc();
  auto const geometry = LevelGeometry(package, level);
  dt = geometry.CellSize(0);
  auto const& sponge = package.sponge_layout.boxes;
  if (mappings.empty())
    mappings.push_back(mapping);
  Require(int(mappings.size()) == LevelCount(package), "missing level mapping");
  std::vector<amrex::BoxArray> covered(mappings.size());
  std::vector<std::unique_ptr<amrex::FabArrayBase>> layouts;
  for (int l = 0; l < LevelCount(package); ++l) {
    if (l + 1 < LevelCount(package))
      covered[l] = amrex::coarsen(LevelBoxes(package, l + 1), 2);
    layouts.push_back(std::make_unique<amrex::FabArrayBase>(
        LevelBoxes(package, l), mappings[l], 1, 0));
  }
  auto owner = [&](Cell const& key) {
    auto cell = Position(key);
    auto hits = LevelBoxes(package, key[0])
                    .intersections(amrex::Box(cell, cell), true, 0);
    return hits.empty() ? -1 : hits.front().first;
  };
  Needs local;
  Peers remote;
  // Keep support contiguous while subscriptions are negotiated. Per-row
  // allocations would dominate startup on large, mostly planar surfaces.
  using Term = std::pair<Cell, double>;
  struct Target {
    Index begin, end;
    bool remote;
  };
  std::vector<Term> support;
  std::vector<Target> targets;
  std::vector<Index> boundaries{0};
  for (int group = 0; group < int(groups.size()); ++group) {
    for (auto const& surface : groups[group].surfaces) {
      for (auto const& point : surface.points) {
        auto fail = [&](amrex::IntVect const& cell) {
          std::ostringstream out;
          out << "FW-H invalid support surface=" << surface.name
              << " level=" << level << " surfel_id=" << point.id
              << " centroid=(" << point.centroid[0] << "," << point.centroid[1]
              << "," << point.centroid[2] << ") required_cell=" << cell;
          amrex::Abort(out.str());
        };
        if (!covered[point.level].empty() &&
            covered[point.level].contains(point.cell))
          fail(point.cell);
        auto const& stencil = point.stencil;
        auto& target =
            targets.emplace_back(Target{Index(support.size()), 0, false});
        for (int k = 0; k < stencil.count; ++k) {
          auto const& source = stencil.sources[k];
          Cell key{source.level, source.cell[0], source.cell[1],
                   source.cell[2]};
          int const block = owner(key);
          if (block < 0 ||
              (!covered[key[0]].empty() &&
               covered[key[0]].contains(source.cell)) ||
              (source.level == 0 && !sponge.empty() &&
               sponge.contains(source.cell)))
            fail(source.cell);
          int const peer = mappings[key[0]][block];
          auto& uses = peer == rank ? local[key] : remote[peer][key];
          if (uses.empty() || uses.back() != group)
            uses.push_back(group);
          target.remote |= peer != rank;
          support.emplace_back(key, source.weight);
        }
        target.end = support.size();
        // Sum by global source coordinate regardless of rank or partition.
        std::sort(support.begin() + target.begin, support.end());
      }
    }
    boundaries.push_back(targets.size());
  }
  auto const requests = Subscribe(remote, tag);
  for (auto const& [peer, cells] : requests) {
    for (auto const& [key, uses] : cells) {
      auto& active = local[key];
      active.insert(active.end(), uses.begin(), uses.end());
      std::sort(active.begin(), active.end());
      active.erase(std::unique(active.begin(), active.end()), active.end());
    }
  }
  std::map<Cell, Index> slots;
  std::vector<Source> owned;
  Buckets(local, [&](auto const& active, auto const& cells) {
    int previous = -1;
    for (auto const& key : cells) {
      int const block = owner(key);
      if (previous != key[0]) {
        previous = key[0];
        reads.push_back({active, Index(owned.size()), 0, previous});
      }
      ++reads.back().count;
      Require(block >= 0 && mappings[key[0]][block] == rank,
              "incorrect source owner");
      if (mask.Enabled()) {
        auto const& entries = mask.Entries(key[0], block);
        auto offset = LevelBoxes(package, key[0])[block].index(Position(key));
        auto it = std::lower_bound(
            entries.begin(), entries.end(), offset,
            [](auto const& e, auto index) { return e.offset < index; });
        if (it != entries.end() && it->offset == offset) {
          std::ostringstream out;
          out << "FW-H solid or cut source level=" << level
              << " required_cell=" << Position(key);
          amrex::Abort(out.str());
        }
      }
      slots.emplace(key, owned.size());
      owned.push_back(
          {layouts[key[0]]->localindex(block), key[1], key[2], key[3]});
    }
  });
  std::vector<Index> outgoing;
  for (auto const& [peer, cells] : requests)
    Buckets(cells, [&](auto const& active, auto const& keys) {
      sends.push_back(
          {active, Index(outgoing.size()), Index(keys.size()), peer});
      for (auto const& key : keys)
        outgoing.push_back(slots.at(key));
    });
  Index incoming = 0;
  for (auto const& [peer, cells] : remote)
    Buckets(cells, [&](auto const& active, auto const& keys) {
      receives.push_back({active, incoming, Index(keys.size()), peer});
      for (auto const& key : keys)
        slots.emplace(key, Index(owned.size()) + incoming++);
    });
  std::vector<Link> terms;
  std::vector<Row> ordered;
  terms.reserve(support.size());
  ordered.reserve(targets.size());
  Index output_size = 0;
  for (int group = 0; group < int(groups.size()); ++group) {
    Segment segment{boundaries[group], 0, 0, output_size};
    auto const limit = groups[group].row_limit;
    bool const split = groups[group].rounds > 1;
    output_size +=
        std::min<Index>(limit, boundaries[group + 1] - segment.start);
    for (bool dependent : {false, true})
      for (Index i = segment.start; i < boundaries[group + 1]; ++i) {
        auto const& target = targets[i];
        if ((split || target.remote) != dependent)
          continue;
        Index const start = terms.size();
        for (Index k = target.begin; k < target.end; ++k) {
          auto const& [key, weight] = support[k];
          terms.push_back({slots.at(key), weight});
        }
        // Multi-round groups stay in file order and reuse one result slot
        // range after all remote source values have arrived.
        ordered.push_back({start, Index(terms.size()),
                           segment.output + (i - segment.start) % limit});
        stats.local_rows += !target.remote;
        ++(dependent ? segment.remote : segment.local);
      }
    segments.push_back(segment);
  }
  Upload(owned, sources);
  Upload(outgoing, exports);
  Upload(terms, links);
  Upload(ordered, rows);
  values.resize(owned.size() + incoming);
  packed.resize(outgoing.size());
  output.resize(output_size);
  send.resize(outgoing.size());
  receive.resize(incoming);
  stats.send_peers = requests.size();
  stats.receive_peers = remote.size();
  stats.rows = targets.size();
  stats.links = terms.size();
  stats.sources = owned.size();
  stats.send = send.size();
  stats.receive = incoming;
  stats.device_bytes =
      sizeof(int) + sources.size() * sizeof(Source) +
      links.size() * sizeof(Link) + rows.size() * sizeof(Row) +
      exports.size() * sizeof(Index) +
      (values.size() + packed.size() + output.size()) * sizeof(Macro);
  stats.pinned_bytes =
      sizeof(int) + (send.size() + receive.size()) * sizeof(Macro);
  build = amrex::second() - started;
  amrex::Long totals[] = {
      stats.rows,    stats.links,        stats.sources,      stats.send,
      stats.receive, stats.device_bytes, stats.pinned_bytes, stats.rows == 0};
  amrex::Long peaks[8];
  std::copy_n(totals, 8, peaks);
  mpi::ReduceLongSum(totals, 8);
  mpi::ReduceLongMax(peaks, 8);
  Require(totals[3] == totals[4], "unbalanced subscriptions");
  amrex::Print() << "FWH_PLAN level=" << level << " rows=" << totals[0]
                 << " weights=" << totals[1] << " sources=" << totals[2]
                 << " remote=" << totals[3] << " empty=" << totals[7]
                 << " max_rows=" << peaks[0] << " max_sources=" << peaks[2]
                 << " max_send=" << peaks[3] << " max_recv=" << peaks[4]
                 << " max_device_bytes=" << peaks[5]
                 << " max_pinned_bytes=" << peaks[6] << "\n";
}
} // namespace lbm3d::fwh
