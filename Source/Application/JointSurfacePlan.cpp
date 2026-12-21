#include "JointSurfacePlan.H"
#include "CheckpointBlocks.H"
#include <GridQuery.H>
#include <StagedTextFile.H>
#include <InitialStateWriter.H>
#include <filesystem>
#include <BlockArchive.H>
#include <OutputMask.H>
#include <SolidSurface.H>
#include <SurfaceSeries.H>
#include <iomanip>
#include <set>
#include <sstream>
namespace lbm3d::surface {
namespace {
namespace pd = amrex::ParallelDescriptor;
std::string Key(JointState const& s) {
  std::ostringstream out;
  out << "FWH_JOINT_1 " << s.package << " " << s.step << " " << s.domains.size()
      << " " << s.manifest;
  for (auto [id, state] : s.domains)
    out << " " << id << " " << state;
  return out.str() + "\n";
}
std::string Seal(std::string const& text) {
  return std::to_string(case_io::Digest(text.data(), text.size())) + "\n" +
         text;
}
void Agree(std::string const& key, std::string const& error) {
  auto local = case_io::Digest(key.data(), key.size());
  auto root = local;
  pd::Bcast(&root, 1, pd::IOProcessorNumber());
  int bad = local != root || !error.empty();
  pd::ReduceIntMax(bad);
  if (bad)
    throw std::runtime_error(
        "surface_sampling joint state: " +
        (error.empty() ? "rank mismatch or peer rejection" : error));
}
std::string Unseal(JointState const& state, std::string const& record) {
  if (!state.step && record.empty())
    return {};
  const auto key = Key(state);
  auto start = record.find('\n');
  if (!state.step || start == std::string::npos ||
      record.substr(start + 1, key.size()) != key ||
      record != Seal(record.substr(start + 1)))
    throw std::runtime_error("joint checkpoint authorization mismatch");
  return record.substr(start + 1 + key.size());
}
} // namespace
struct JointSurfacePlan::Wall {
  CaseRegion region;
  amrex::BoxArray boxes;
  amrex::DistributionMapping mapping;
  amrex::Geometry geometry;
  OutputMask mask;
  SolidSurface sampler;
  MomentFrame frame;
  Motion motion;
  explicit Wall(RegionGrid& g)
      : region(g.region), boxes(g.boxes), mapping(g.mapping),
        geometry(g.geometry),
        sampler(region.body, region.field_level, g.facets) {
    mask.AddLevel(region.field_level, g.geometry, boxes, g.fluid);
    auto const& m = region.motion;
    motion = {region.body, m.center, m.axis, m.AngularSpeed(), m.Angle(0.), 0.};
  }
};
JointSurfacePlan::~JointSurfacePlan() = default;
JointSurfacePlan::JointSurfacePlan(std::string path, SamplingWindow schedule,
                                   double coarse_dt,
                                   std::vector<RegionGrid> grids,
                                   JointState initial,
                                   std::string const& record)
    : dt(coarse_dt), window(schedule), current(initial) {
  std::sort(grids.begin(), grids.end(), [](auto const& a, auto const& b) {
    return a.region.body < b.region.body;
  });
  std::ostringstream key;
  key << std::setprecision(17) << Key(initial) << std::quoted(path) << dt << " "
      << window.begin << " " << window.end << " " << window.interval << " "
      << std::quoted(record);
  std::string error, history;
  try {
    if (grids.empty() || (initial.step && !initial.manifest) ||
        initial.step < 0 || !initial.domains.count(0) || window.begin < 1 ||
        window.interval < 1 || window.end < window.begin)
      throw std::runtime_error("invalid regions, background or window");
    history = Unseal(initial, record);
    std::vector<CaseRegion> regions;
    for (auto const& g : grids)
      regions.push_back(g.region);
    ValidateCaseRegions(regions, dt);
    for (auto const& g : grids) {
      auto const& r = g.region;
      if (!initial.domains.count(r.id) ||
          r.body != "rotor_" + std::to_string(r.id) ||
          r.motion.axis != RigidRotation::Point{1., 0., 0.} ||
          r.motion_level > r.field_level ||
          (r.velocity != VelocityFrame::CorrectedRelative &&
           r.velocity != VelocityFrame::InertialAbsolute) ||
          r.facet_identity.empty() || r.support_identity.empty() ||
          g.subdivisions <= 0 || !g.valid ||
          g.geometry.CellSize(0) != std::ldexp(dt, -r.field_level))
        throw std::runtime_error("invalid region metadata " + r.body);
      key << " " << r.id << " " << r.field_level << " " << r.motion_level << " "
          << int(r.velocity) << " " << r.motion.AngularSpeed() << " "
          << r.motion.Angle(0.) << " " << std::quoted(r.facet_identity) << " "
          << std::quoted(r.support_identity) << " " << g.subdivisions;
      for (auto x : r.motion.center)
        key << " " << x;
      auto fine = amrex::refine(g.geometry.Domain(), g.subdivisions);
      auto const layout_error =
          grid::CellLayoutError(g.boxes, g.mapping, &g.geometry.Domain());
      if (!layout_error.empty())
        throw std::runtime_error(r.body + " " + layout_error);
      if (g.facets.size() != g.fluid.size())
        throw std::runtime_error(r.body + " missing geometry blocks");
      std::set<int> fluid;
      for (auto const& block : g.fluid) {
        int id = block.box_id;
        if (id < 0 || id >= g.boxes.size() || g.mapping[id] != pd::MyProc() ||
            !fluid.insert(id).second)
          throw std::runtime_error(r.body + " invalid fluid owner");
      }
      for (int id = 0; id < g.boxes.size(); ++id)
        if (g.mapping[id] == pd::MyProc() && !fluid.count(id))
          throw std::runtime_error(r.body + " incomplete region geometry");
      std::set<int> seen;
      for (auto const& block : g.facets) {
        int b = block.box_id;
        if (b < 0 || b >= g.boxes.size() || g.mapping[b] != pd::MyProc() ||
            !seen.insert(b).second)
          throw std::runtime_error(r.body + " invalid facet owner");
        std::set<std::uint64_t> ids;
        for (auto const& f : block.facets) {
          auto cell = amrex::IntVect(f.surfel_cell);
          double norm = 0;
          for (auto x : f.normal)
            norm += x * x;
          if (!g.boxes[b].contains(cell) || !g.valid(cell) ||
              !ids.insert(f.subcell_id).second ||
              f.subcell_id >= std::uint64_t(fine.numPts()) ||
              amrex::coarsen(fine.atOffset(f.subcell_id), g.subdivisions) !=
                  cell ||
              !(std::abs(norm - 1) < 2e-12))
            throw std::runtime_error(r.body +
                                     " invalid facet identity or support");
        }
      }
    }
  } catch (std::exception const& e) {
    error = e.what();
  }
  Agree(key.str(), error);
  std::vector<QuadSurface> geometry;
  for (auto& g : grids) {
    auto const& r = g.region;
    auto& w = *walls.emplace_back(std::make_unique<Wall>(g));
    auto& out =
        geometry.emplace_back(w.sampler.Describe(r.body, g.geometry.Domain()));
    out.motion = w.motion;
    std::ostringstream identity;
    identity << "joint-visible-r3-v1 " << current.package << " " << r.id << " "
             << r.field_level << " " << r.motion_level << " " << int(r.velocity)
             << " " << std::quoted(r.facet_identity) << " "
             << std::quoted(r.support_identity);
    out.region_binding = identity.str();
    w.sampler.Prepare(g.geometry, w.boxes, w.mapping, w.mask, r.body, g.facets,
                      SupportSearch::VisibleThreeCellRetry);
    w.sampler.CheckRegion(w.boxes, g.valid);
  }
  sink = MakeSeries(path, window, dt, std::move(geometry), initial.step,
                    initial.step != 0, history,
                    [this](std::string value) { saved = std::move(value); });
  sink->Prepare(false);
  // Reuse the verified authorization only at the restored step. Flushing
  // before advancing would close the private history needed by the next frame.
  saved = std::move(history);
}
void JointSurfacePlan::Sample(JointState const& state,
                              std::vector<RegionMoments> const& views) {
  std::map<int, RegionMoments const*> by_id;
  std::set<amrex::MultiFab const*> fields;
  std::string error;
  try {
    if (state.package != current.package || state.step <= current.step ||
        state.domains.size() != current.domains.size() ||
        !window.Due(state.step) ||
        window.Through(state.step) != window.Through(current.step) + 1 ||
        views.size() != walls.size())
      throw std::runtime_error("incomplete state or skipped sample");
    for (auto const& item : current.domains)
      if (!state.domains.count(item.first))
        throw std::runtime_error("missing domain " +
                                 std::to_string(item.first));
    for (auto const& v : views)
      if (!by_id.emplace(v.id, &v).second || !v.data ||
          !fields.insert(v.data).second)
        throw std::runtime_error("missing or aliased region field");
    for (auto const& p : walls) {
      auto const& r = p->region;
      auto it = by_id.find(r.id);
      if (it == by_id.end())
        throw std::runtime_error(r.body + " missing field");
      auto const& v = *it->second;
      r.ValidateClock(state.step, dt, v.step, v.dt, v.time, v.angle);
      if (v.state != state.domains.at(r.id) || v.level != r.field_level ||
          v.velocity != r.velocity || v.data->nComp() != 4 ||
          v.data->boxArray() != p->boxes ||
          v.data->DistributionMap() != p->mapping)
        throw std::runtime_error(r.body +
                                 " field identity, frame or layout mismatch");
    }
  } catch (std::exception const& e) {
    error = e.what();
  }
  Agree(Key(state), error);
  rows.clear();
  MomentCost cost;
  for (auto& p : walls) {
    auto const& v = *by_id.at(p->region.id);
    rows.push_back(p->sampler.Sample(
        *v.data, v.step, p->mask, p->frame, cost, transfer,
        v.velocity == VelocityFrame::CorrectedRelative ? &p->motion : nullptr,
        v.angle));
  }
  sink->Frame(state.step, state.step * dt, rows);
  current = state;
  saved.clear();
}
std::string JointSurfacePlan::Checkpoint() {
  if (!current.manifest || current.step == 0)
    throw std::runtime_error("joint checkpoint requires committed metadata");
  if (saved.empty())
    sink->Flush(current.step, false);
  if (saved.empty())
    throw std::runtime_error("missing surface prefix");
  return Seal(Key(current) + saved);
}
namespace {
std::string DomainPath(std::string const& path, int id) {
  return path + "/Domain_" + std::to_string(id);
}
std::string Metadata(JointState const& s) {
  std::ostringstream out;
  out << "LBM3D_JOINT_1 " << sizeof(Population) << " " << s.package << " "
      << s.step << " " << s.domains.size();
  for (auto [id, value] : s.domains)
    out << " " << id << " " << value;
  return out.str() + "\n";
}
std::uint64_t Identity(std::string const& text) {
  return case_io::Digest(text.data(), text.size());
}
std::string ReadText(std::string const& path) {
  amrex::Vector<char> bytes;
  pd::ReadAndBcastFile(path, bytes, false);
  if (bytes.size() < 2)
    throw std::runtime_error("missing joint checkpoint " + path);
  return std::string(bytes.data(), bytes.size() - 1);
}
bool Commit(std::string const& path, std::string const& text) {
  StagedTextFile file;
  return file.Create(path + ".tmp") && (file.Stream() << text) &&
         file.Finish(path);
}
} // namespace
JointRestart::JointRestart(std::string path, std::uint64_t package,
                           std::vector<int> const& ids)
    : directory(std::move(path)), state{package, 0, {}} {
  std::string error;
  for (int id : ids)
    if (id < 0 || !state.domains.emplace(id, 0).second)
      error = "invalid joint domain";
  if (!state.domains.count(0))
    error = "missing joint background";
  Agree(directory + "\n" + Key(state), error);
  if (directory.empty())
    return;
  auto marker = ReadText(directory + "/Complete");
  auto header = ReadText(directory + "/Header");
  if (marker != std::to_string(Identity(header)) + "\n")
    throw std::runtime_error("joint checkpoint marker mismatch");
  std::istringstream in(header);
  std::string version;
  std::size_t size, count;
  std::uint64_t stored;
  if (!(in >> version >> size >> stored >> state.step >> count) ||
      state.step <= 0 || count != ids.size())
    throw std::runtime_error("invalid joint header");
  for (auto& [id, value] : state.domains) {
    int key;
    if (!(in >> key >> value) || key != id)
      throw std::runtime_error("joint domain mismatch");
  }
  auto meta = Metadata(state);
  if (header.compare(0, meta.size(), meta) != 0)
    throw std::runtime_error("joint package or storage mismatch");
  state.manifest = Identity(meta);
  extension = header.substr(meta.size());
  Unseal(state, extension);
}
void JointRestart::Configure(int id, CaseDefinition& definition) const {
  auto value = state.domains.at(id);
  if (!state.step)
    return;
  definition.initial_condition = [value, path = DomainPath(directory, id),
                                  step = state.step](InitialStateWriter& w) {
    w.RestoreRaw(step, [&](DistributionFab& data) {
      return checkpoint_blocks::Restore(value, data, path, w.Geom(), step);
    });
  };
}
void JointSurfacePlan::Publish(MultiRegionDriver const& driver,
                               std::string const& path) {
  JointState next{current.package, driver.Step(), {}};
  std::map<int, LBM3D const*> levels;
  std::string error;
  try {
    if (next.step != current.step + 1LL)
      throw std::runtime_error("missed joint step");
    for (auto const& s : driver.SynchronizedStates()) {
      if (!current.domains.count(s.id) ||
          !levels.emplace(s.id, s.level).second ||
          s.level->Step() != next.step || s.level->TimeStep() != dt)
        throw std::runtime_error("unsynchronized joint domain");
      next.domains.emplace(s.id, 0);
    }
    if (levels.size() != current.domains.size())
      throw std::runtime_error("incomplete joint domains");
    for (auto const& p : walls) {
      auto const& s = driver.RequireRegion(p->region, next.step, dt);
      auto const& data = s.level->DistributionState();
      auto const& geom = s.level->DomainGeometry();
      if (s.velocity != p->region.velocity || data.boxArray() != p->boxes ||
          data.DistributionMap() != p->mapping ||
          geom.Domain() != p->geometry.Domain() ||
          !std::equal(geom.ProbLo(), geom.ProbLo() + 3, p->geometry.ProbLo()) ||
          !std::equal(geom.ProbHi(), geom.ProbHi() + 3, p->geometry.ProbHi()))
        throw std::runtime_error(s.name + " joint layout or frame mismatch");
    }
  } catch (std::exception const& e) {
    error = e.what();
  }
  Agree(Key(next) + path, error);
  if (window.Due(next.step)) {
    rows.clear();
    MomentCost cost;
    for (auto& p : walls) {
      const auto& s = driver.RequireRegion(p->region, next.step, dt);
      p->frame.Begin();
      rows.push_back(p->sampler.Sample(
          *s.level, p->mask, p->frame, cost, transfer,
          s.velocity == VelocityFrame::CorrectedRelative ? &p->motion : nullptr,
          s.angle));
    }
    sink->Frame(next.step, next.step * dt, rows);
  }
  current = next;
  saved.clear();
  if (path.empty())
    return;
  int failed = 0;
  if (pd::IOProcessor()) {
    std::error_code ec;
    failed = !std::filesystem::create_directory(path, ec);
  }
  pd::ReduceIntMax(failed);
  if (failed)
    throw std::runtime_error("cannot reserve joint checkpoint " + path);
  amrex::Long extra = 0;
  std::vector<char> archive_buffer;
  for (auto [id, level] : levels)
    current.domains.at(id) = checkpoint_blocks::Write(
        *level, DomainPath(path, id), extra, archive_buffer);
  auto meta = Metadata(current);
  current.manifest = Identity(meta);
  auto header = meta + Checkpoint();
  Agree(header, {});
  if (pd::IOProcessor()) {
    failed =
        !Commit(path + "/Header", header) ||
        !Commit(path + "/Complete", std::to_string(Identity(header)) + "\n");
  }
  pd::ReduceIntMax(failed);
  if (failed)
    throw std::runtime_error("joint checkpoint publication failed " + path);
}
void JointSurfacePlan::Finish() { sink->Flush(current.step, true); }
} // namespace lbm3d::surface
