#ifndef LBM3D_TEST_INTERFACE_BENCH_H_
#define LBM3D_TEST_INTERFACE_BENCH_H_
#include "FwhPlan.H"
#include "SampleReference.H"
#include <map>
#include <set>

namespace interface_bench {
using namespace lbm3d;
namespace mpi = amrex::ParallelDescriptor;
using Plan = fwh::LevelPlan;
using Index = Plan::Index;
using Solvers = std::array<LBM3D const*, 2>;
using Key = std::uint32_t;
struct Metadata {
  int owner;
  Plan::Source source;
};
struct Trial {
  Plan plan;
  std::array<Index, 3> offsets{};
  std::vector<Key> ids;
  std::vector<fwh::Macro> host;

  // Replicated, small fixture input for one or two ranks only. No field
  // replication. The production exchange runs on unique owned slots.
  void Build(Solvers const& levels, std::string const& file) {
    int rank = mpi::MyProc(), peer = 1 - rank;
    std::map<Key, Metadata> cache;
    auto locate = [&](Key key) -> Metadata const& {
      auto [entry, added] = cache.try_emplace(key);
      if (added) {
        int level = key >> 21;
        AMREX_ALWAYS_ASSERT(level < 2);
        amrex::IntVect cell((key >> 14) & 127, (key >> 7) & 127, key & 127);
        auto const& state = levels[level]->DistributionState();
        auto hits = state.boxArray().intersections(amrex::Box(cell, cell));
        AMREX_ALWAYS_ASSERT(hits.size() == 1);
        int block = hits.front().first;
        int owner = state.DistributionMap()[block];
        entry->second = {owner,
                         {owner == rank ? state.localindex(block) : -1, cell[0],
                          cell[1], cell[2]}};
      }
      return entry->second;
    };
    std::set<Key> owned, incoming, outgoing;
    std::vector<Plan::Link> links;
    std::vector<Plan::Row> rows;
    std::ifstream in(file, std::ios::binary);
    auto read = [&](auto& value) {
      in.read(reinterpret_cast<char*>(&value), sizeof(value));
      AMREX_ALWAYS_ASSERT(in.good());
    };
    Key size;
    read(size);
    for (Key id = 0; id < size; ++id) {
      Key center, count;
      read(center);
      read(count);
      int dest = locate(center).owner;
      Index first = links.size();
      bool remote = false;
      for (Key j = 0; j < count; ++j) {
        Key key;
        double weight;
        read(key);
        read(weight);
        int src = locate(key).owner;
        if (src == rank) {
          owned.insert(key);
          if (dest != rank)
            outgoing.insert(key);
        } else if (dest == rank) {
          incoming.insert(key);
          remote = true;
        }
        if (dest == rank)
          links.push_back({key, weight});
      }
      if (dest == rank) {
        rows.push_back({first, Index(links.size()),
                        remote ? -Index(ids.size()) - 1 : Index(ids.size())});
        ids.push_back(id);
      }
    }
    std::map<Key, Index> slots;
    std::vector<Plan::Source> sources;
    for (auto key : owned) {
      slots.emplace(key, slots.size());
      sources.push_back(locate(key).source);
      if (!(key >> 21))
        ++offsets[1];
    }
    offsets[2] = sources.size();
    for (auto key : incoming)
      slots.emplace(key, slots.size());
    for (auto& link : links)
      link.slot = slots.at(link.slot);
    std::vector<Index> exports;
    for (auto key : outgoing)
      exports.push_back(slots.at(key));
    auto middle = std::stable_partition(
        rows.begin(), rows.end(), [](auto row) { return row.output >= 0; });
    for (auto it = middle; it != rows.end(); ++it)
      it->output = -it->output - 1;
    auto upload = [](auto& device, auto const& src) {
      device.resize(src.size());
      if (!src.empty())
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, src.begin(), src.end(),
                         device.begin());
    };
    upload(plan.rows, rows);
    upload(plan.links, links);
    upload(plan.sources, sources);
    upload(plan.exports, exports);
    plan.output.resize(rows.size());
    plan.values.resize(slots.size());
    host.resize(rows.size());
    plan.packed.resize(exports.size());
    plan.send.resize(exports.size());
    plan.receive.resize(incoming.size());
    if (!incoming.empty())
      plan.receives.push_back({{0}, 0, Index(incoming.size()), peer});
    if (!exports.empty())
      plan.sends.push_back({{0}, 0, Index(exports.size()), peer});
    auto& group = plan.groups.emplace_back();
    group.clock = {0, INT_MAX, 1};
    group.level = 0;
    group.name = "interface";
    plan.segments.push_back({0, middle - rows.begin(), rows.end() - middle, 0});
    plan.tag = mpi::SeqNum();
  }
  void Sample(Solvers const& levels, bool save = false) {
    // Read the two physical AA containers into the production plan's
    // source slots before dispatch. Its single-level reads list stays empty.
    auto* values = plan.values.data();
    auto const* src = plan.sources.data();
    plan.gather.Start();
    for (int l = 0; l < 2; ++l) {
      auto first = offsets[l], count = offsets[l + 1] - first;
      if (!count)
        continue;
      auto reader = levels[l]->MakePhysicalPopulationReader();
      auto fields = levels[l]->DistributionState().const_arrays();
      amrex::ParallelFor(count, [=] AMREX_GPU_DEVICE(Index i) noexcept {
        auto s = src[first + i];
        auto m = reader.ReadMoments(fields[s.local], s.local, s.i, s.j, s.k);
        values[first + i] = {m.rho, m.ux, m.uy, m.uz};
      });
    }
    plan.gather.Stop();
    plan.Sample(*levels[0],
                [&](auto const&, auto const&, auto data, std::size_t count) {
                  if (save && count)
                    amrex::Gpu::copy(amrex::Gpu::deviceToHost, data,
                                     data + count, host.begin());
                });
    if (host.empty())
      amrex::Gpu::streamSynchronize();
    plan.gather.Collect();
  }
};

// Off-line bounds of the true source pressures. Do not include these
// extra copies or the host diagnostics in the timed sampling path.
void Pulse(std::string const& directory, std::string const& prefix, int steps) {
  auto package = ReadCasePackage(directory);
  AMREX_ALWAYS_ASSERT(mpi::NProcs() == 1 && LevelCount(package) == 2);
  SolverParameters parameters(.0004);
  parameters.max_step = steps;
  CaseDefinition initial;
  initial.boundary = package.boundary;
  initial.initial_condition = [](InitialStateWriter& writer) {
    double h = writer.Geom().CellSize(0);
    writer.Fill([=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      double x = (i + .5) * h - 32, y = (j + .5) * h - 32,
             z = (k + .5) * h - 32;
      double g = 1 - (x * x + y * y + z * z) / 64;
      return Moments{1 + (g > 0 ? 3.e-5 * g * g * g * g * g * g : 0.), 0., 0.,
                     0.};
    });
  };
  std::vector<GridLayout> layouts;
  for (int l = 0; l < 2; ++l)
    layouts.push_back({LevelBoxes(package, l),
                       CaseMapper({}).SelectLevel(directory, package, l)});
  FixedHierarchyDriver driver(
      parameters, {initial, initial},
      {LevelGeometry(package, 0), LevelGeometry(package, 1)},
      std::move(layouts));
  Solvers levels{&driver.Level(0), &driver.Level(1)};
  std::array<Trial, 4> tests;
  std::array<std::vector<Plan::Row>, 4> rows;
  std::array<std::vector<Plan::Link>, 4> links;
  std::ofstream output("bounds.bin", std::ios::binary);
  auto record = [&](auto const&) {
    AMREX_ALWAYS_ASSERT(levels[1]->Step() == 2 * levels[0]->Step());
    for (int i = 0; i < 4; ++i) {
      auto& t = tests[i];
      auto& p = t.plan;
      if (!levels[0]->Step()) {
        t.Build(levels, prefix + std::to_string(i) + ".bin");
        rows[i].resize(p.rows.size());
        links[i].resize(p.links.size());
        amrex::Gpu::copy(amrex::Gpu::deviceToHost, p.rows.begin(), p.rows.end(),
                         rows[i].begin());
        amrex::Gpu::copy(amrex::Gpu::deviceToHost, p.links.begin(),
                         p.links.end(), links[i].begin());
      }
      t.Sample(levels, true);
      std::vector<fwh::Macro> values(p.values.size());
      amrex::Gpu::copy(amrex::Gpu::deviceToHost, p.values.begin(),
                       p.values.end(), values.begin());
      std::vector<std::array<double, 6>> frame(rows[i].size());
      for (auto row : rows[i]) {
        double lo = 1.e30, hi = -1.e30;
        for (auto j = row.begin; j < row.end; ++j) {
          double rho = values[links[i][j].slot].rho;
          lo = std::min(lo, rho);
          hi = std::max(hi, rho);
        }
        auto m = t.host[row.output];
        frame[row.output] = {(m.rho - 1) / 3, m.ux,        m.uy, m.uz,
                             (lo - 1) / 3,    (hi - 1) / 3};
      }
      output.write(reinterpret_cast<char const*>(frame.data()),
                   frame.size() * sizeof(frame[0]));
    }
  };
  driver.Run(record, nullptr, record);
  output.close();
  AMREX_ALWAYS_ASSERT(output.good());
}

void Run(std::string const& directory, std::string const& prefix, int steps,
         int repeats) {
  auto package = ReadCasePackage(directory);
  AMREX_ALWAYS_ASSERT(LevelCount(package) == 2 && steps > 0 && repeats > 0);
  Solvers levels;
  std::array<std::unique_ptr<LBM3D>, 2> storage;
  int rank = mpi::MyProc();
  for (int l = 0; l < 2; ++l) {
    auto mapping = CaseMapper({}).SelectLevel(directory, package, l);
    auto geom = LevelGeometry(package, l);
    CaseDefinition def;
    def.boundary = package.boundary;
    def.initial_condition = [](InitialStateWriter& writer) {
      double h = writer.Geom().CellSize(0);
      writer.Fill([=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        double phase = 6.2831853071795864769 * h *
                       ((i + .5) + 2 * (j + .5) + 2 * (k + .5)) / 24.;
        return Moments{1 + .005 * ::cos(phase), .005 * ::sin(phase),
                       .0001 * h * (i - 2 * j + k), .001};
      });
    };
    storage[l] = std::make_unique<LBM3D>(
        .01, std::move(def), geom,
        GridLayout{LevelBoxes(package, l), mapping, l == 0});
    storage[l]->InitData();
    levels[l] = storage[l].get();
  }
  std::ofstream out(prefix + std::to_string(rank) + ".txt");
  out << std::setprecision(14);
  std::array<Trial, 4> tests;
  for (int i = 0; i < 4; ++i) {
    auto& t = tests[i];
    auto path = prefix + std::to_string(i);
    t.Build(levels, path + ".bin");
    t.Sample(levels, true);
    std::ofstream result(path + "." + std::to_string(rank) + ".out",
                         std::ios::binary);
    for (std::size_t j = 0; j < t.ids.size(); ++j) {
      result.write(reinterpret_cast<char*>(&t.ids[j]), sizeof(Key));
      result.write(reinterpret_cast<char*>(&t.host[j]), sizeof(fwh::Macro));
    }
    AMREX_ALWAYS_ASSERT(result.good());
  }
  for (int r = 0; r < repeats; ++r)
    for (int j = 0; j < 4; ++j) {
      int i = (r + j) % 4;
      auto& t = tests[i];
      auto& p = t.plan;
      for (int w = 0; w < 8; ++w)
        t.Sample(levels);
      p.gather.seconds = p.independent.seconds = p.dependent.seconds = p.wait =
          0;
      amrex::Gpu::streamSynchronize();
      mpi::Barrier();
      auto start = amrex::second();
      for (int k = 0; k < steps; ++k)
        t.Sample(levels);
      amrex::Gpu::streamSynchronize();
      double scale = 1.e6 / steps;
      auto elapsed = (amrex::second() - start) * scale;
      auto bytes = p.sources.size() * sizeof(Plan::Source) +
                   p.values.size() * sizeof(fwh::Macro) +
                   p.packed.size() * sizeof(fwh::Macro) +
                   p.output.size() * sizeof(fwh::Macro) +
                   p.rows.size() * sizeof(Plan::Row) +
                   p.links.size() * sizeof(Plan::Link) +
                   p.exports.size() * sizeof(Index);
      out << r << " " << i << " " << t.ids.size() << " " << p.sources.size()
          << " " << p.links.size() << " " << p.send.size() << " "
          << p.receive.size() << " " << p.segments.front().remote << " "
          << bytes << " " << elapsed << " " << p.gather.seconds * scale << " "
          << (p.independent.seconds + p.dependent.seconds) * scale << " "
          << p.wait * scale << "\n";
    }
}
} // namespace interface_bench
#endif
