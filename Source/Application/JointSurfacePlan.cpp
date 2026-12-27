#include "JointSurfacePlan.H"
#include "CheckpointBlocks.H"
#include <AMReX_Gpu.H>
#include <ArchiveCollectives.H>
#include <GridQuery.H>
#include <StagedTextFile.H>
#include <InitialStateWriter.H>
#include <BlockArchive.H>
#include <OutputMask.H>
#include <PhysicalStateDiagnostics.H>
#include <SolidSurface.H>
#include <SurfaceSeries.H>
#include <SurfaceSupport.H>
#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <utility>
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
  // Prefer the first local diagnostic over a mismatch caused by an
  // incomplete key. Only a rejected call broadcasts diagnostic text.
  int status = local == root ? -1 : 0;
  if (!error.empty())
    status = pd::NProcs() - pd::MyProc();
  pd::ReduceIntMax(status);
  if (status < 0)
    return;
  if (status == 0)
    throw std::runtime_error("surface_sampling joint state: rank mismatch");
  int const owner = pd::NProcs() - status;
  auto const message = case_io::FailureMessage(owner, error);
  throw std::runtime_error("surface_sampling joint state: rank=" +
                           std::to_string(owner) + " " + message);
}
// Only ranks building this plan must agree on partitioning. Keep the digest
// out of the restart key and the persistent surface identity.
std::uint64_t CheckLayout(RegionGrid const& g, std::set<int> const& fluid) {
  auto hash = case_io::Digest("", 0);
  auto add = [&](auto const& value) {
    hash = case_io::Digest(reinterpret_cast<char const*>(&value), sizeof(value),
                           hash);
  };
  auto const& geom = g.geometry;
  add(geom.Coord());
  for (int d = 0; d < 3; ++d) {
    add(geom.Domain().smallEnd(d));
    add(geom.Domain().bigEnd(d));
    add(geom.ProbLo(d));
    add(geom.ProbHi(d));
    add(geom.CellSize(d));
    add(geom.isPeriodic(d));
  }
  add(g.boxes.size());
  for (int id = 0; id < g.boxes.size(); ++id) {
    int const owner = g.mapping[id];
    if (owner == pd::MyProc() && !fluid.count(id))
      throw std::runtime_error(g.region.body + " incomplete region geometry");
    auto const box = g.boxes[id];
    int const entry[] = {box.smallEnd(0),
                         box.smallEnd(1),
                         box.smallEnd(2),
                         box.bigEnd(0),
                         box.bigEnd(1),
                         box.bigEnd(2),
                         owner};
    add(entry);
  }
  return hash;
}
bool DeviceReadable(amrex::FArrayBox const& fab) {
  if (!fab.isAllocated() || !fab.arena()->isDeviceAccessible())
    return false;
#ifdef AMREX_USE_CUDA
  // A borrowed pointer may carry the default arena even for external host
  // storage. The kernel must be able to use this exact address.
  if (!fab.nBytesOwned()) {
    cudaPointerAttributes attributes{};
    return cudaPointerGetAttributes(&attributes, fab.dataPtr()) ==
               cudaSuccess &&
           attributes.type != cudaMemoryTypeUnregistered &&
           attributes.devicePointer == fab.dataPtr();
  }
#endif
  return true;
}
// Inspect local descriptors only. FabArray::ok() would enter a collective
// even when another rank has already rejected an earlier input.
void CheckMomentStorage(std::vector<RegionMoments> const& views) {
  struct Range {
    std::uintptr_t begin, end;
    int region;
  };
  std::vector<Range> ranges;
  std::size_t count = 0;
  int local_regions = 0;
  for (auto const& v : views) {
    count += v.data->local_size();
    if (v.data->local_size())
      ++local_regions;
  }
  if (local_regions > 1)
    ranges.reserve(count);
  for (auto const& v : views) {
    auto const& field = *v.data;
    for (int local = 0; local < field.local_size(); ++local) {
      int const id = field.IndexArray()[local];
      auto invalid = [&](char const* reason) {
        return std::runtime_error(std::string(reason) + " in region " +
                                  std::to_string(v.id) + " box " +
                                  std::to_string(id));
      };
      if (!field.defined(id))
        throw invalid("missing FAB");
      auto const& fab = field.atLocalIdx(local);
      if (fab.nComp() != field.nComp() || fab.box() != field.fabbox(id) ||
          !DeviceReadable(fab))
        throw invalid("invalid or GPU-inaccessible FAB");
      // make_alias shifts the first component. Use the view's actual extent,
      // including ghost cells, rather than the allocation's spare capacity.
      auto const begin = reinterpret_cast<std::uintptr_t>(fab.dataPtr());
      auto const points = static_cast<std::size_t>(fab.numPts());
      auto const width = sizeof(amrex::Real) * fab.nComp();
      auto const space = std::numeric_limits<std::uintptr_t>::max() - begin;
      if (!points || points > fab.nBytes() / width || points > space / width)
        throw invalid("invalid FAB extent");
      if (local_regions > 1)
        ranges.push_back({begin, begin + points * width, v.id});
    }
  }
  std::sort(ranges.begin(), ranges.end(),
            [](Range a, Range b) { return a.begin < b.begin; });
  Range active{};
  for (auto const& range : ranges) {
    if (range.begin < active.end && range.region != active.region)
      throw std::runtime_error("aliased region fields " +
                               std::to_string(active.region) + " and " +
                               std::to_string(range.region));
    if (range.end > active.end)
      active = range;
  }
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
  WallGrid grid;
  OutputMask mask;
  SolidSurface sampler;
  MomentFrame frame;
  Motion motion;
  // The constructor checked the common lower bound. The first actual
  // source determines both the AA address lists and the excluded offsets.
  // Keep all frames, but only one upload scratch, as walls bind serially.
  static void CheckFrames(std::vector<std::unique_ptr<Wall>> const& walls,
                          bool direct) {
    // This decision depends only on the agreed entry point and prior
    // bindings, including on ranks with zero rows.
    auto bound = [direct](auto const& wall) {
      return wall->frame.HasSource(direct);
    };
    if (std::all_of(walls.begin(), walls.end(), bound))
      return;
    SampleStorage pending;
    std::size_t scratch = 0;
    for (auto const& wall : walls) {
      if (bound(wall))
        continue;
      SurfaceSamplingPlan::FrameSize frame;
      wall->sampler.IncludeWorkspace(frame, wall->mask, direct);
      if (wall->frame.ReleaseShell())
        pending.Add({frame.binding_host, 0, frame.field_bytes});
      else
        pending.Add(frame.Total());
      scratch = std::max(scratch, frame.binding_scratch);
    }
    pending.Add({scratch});
    MomentFrame::CheckAvailable(pending);
  }

  // Local construction only. Describe and Prepare must wait for Agree.
  Wall(RegionGrid& g, std::vector<FacetProjection> projections)
      : region(g.region), grid{g.geometry, g.boxes, g.mapping},
        sampler(region.body, region.field_level, std::move(g.facets),
                std::move(projections)) {
    auto const error = mask.TryAddLevel(region.field_level, grid.geometry,
                                        grid.boxes, g.fluid);
    if (!error.empty())
      throw std::runtime_error(region.body + " " + error);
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
    walls.reserve(grids.size());
    for (auto& g : grids) {
      auto const& r = g.region;
      if (!initial.domains.count(r.id) || !ValidWallRegion(r, r.body) ||
          !ValidWallVelocity(r) || !HasWallIdentities(r) ||
          g.subdivisions <= 0 || !g.valid ||
          g.geometry.CellSize(0) != std::ldexp(dt, -r.field_level))
        throw std::runtime_error("invalid region metadata " + r.body);
      key << " " << r.id << " " << r.field_level << " " << r.motion_level << " "
          << int(r.velocity) << " " << r.motion.AngularSpeed() << " "
          << r.motion.Angle(0.) << " " << std::quoted(r.facet_identity) << " "
          << std::quoted(r.support_identity) << " " << g.subdivisions;
      for (auto x : r.motion.center)
        key << " " << x;
      auto const fine =
          CheckedSubcellDomain(g.geometry.Domain(), g.subdivisions);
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
      key << " " << CheckLayout(g, fluid);
      std::set<int> seen;
      std::vector<FacetProjection> projections;
      for (auto const& block : g.facets) {
        int b = block.box_id;
        if (b < 0 || b >= g.boxes.size() || g.mapping[b] != pd::MyProc() ||
            !seen.insert(b).second)
          throw std::runtime_error(r.body + " invalid facet owner");
        std::set<std::uint64_t> ids;
        for (auto const& f : block.facets) {
          auto cell = amrex::IntVect(f.surfel_cell);
          if (!g.boxes[b].contains(cell) || !g.valid(cell) ||
              !ids.insert(f.subcell_id).second ||
              f.subcell_id >= std::uint64_t(fine.numPts()) ||
              amrex::coarsen(fine.atOffset(f.subcell_id), g.subdivisions) !=
                  cell)
            throw std::runtime_error(support::Location(r.body, block, f) +
                                     " invalid facet identity or support");
          if (auto const* reason =
                  FacetGeometryError(f, &projections.emplace_back()))
            throw std::runtime_error(support::Location(r.body, block, f) + " " +
                                     reason);
        }
      }
      walls.push_back(std::make_unique<Wall>(g, std::move(projections)));
    }
  } catch (std::exception const& e) {
    error = e.what();
    if (error.empty())
      error = "region geometry validation failed";
  } catch (...) {
    error = "unexpected exception in region geometry validation";
  }
  Agree(key.str(), error);
  std::vector<QuadSurface> geometry;
  for (std::size_t i = 0; i < grids.size(); ++i) {
    auto const& g = grids[i];
    auto const& r = g.region;
    auto& w = *walls[i];
    auto& out =
        geometry.emplace_back(w.sampler.Describe(r.body, g.geometry.Domain()));
    out.motion = w.motion;
    std::ostringstream identity;
    identity << "joint-visible-r3-v1 " << current.package << " " << r.id << " "
             << r.field_level << " " << r.motion_level << " " << int(r.velocity)
             << " " << std::quoted(r.facet_identity) << " "
             << std::quoted(r.support_identity);
    out.region_binding = identity.str();
    w.sampler.Prepare(g.geometry, w.grid.boxes, w.grid.mapping, w.mask, r.body,
                      nullptr, SupportSearch::VisibleThreeCellRetry);
    w.sampler.CheckRegion(w.grid.boxes, g.valid);
  }
  // All region frames remain live. Check their combined requirement
  // before creating a private history image or allocating the first shell.
  SurfaceStorage storage(SurfaceStorage::Ownership::PerRegion);
  bool const sample = window.Through(window.end) > window.Through(initial.step);
  for (auto const& w : walls)
    w->sampler.AddStorage(storage, sample);
  storage.Total(geometry).CheckCapacity(true);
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
      if (!by_id.emplace(v.id, &v).second || !v.data || !v.data->isDefined() ||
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
          !p->grid.SamePartition(*v.data))
        throw std::runtime_error(r.body +
                                 " field identity, frame or layout mismatch");
    }
    CheckMomentStorage(views);
  } catch (std::exception const& e) {
    error = e.what();
  }
  Agree(Key(state), error);
  Wall::CheckFrames(walls, true);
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
  out << "LBM3D_JOINT_2 mpio " << sizeof(Population) << " " << s.package << " "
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
  in >> version;
  std::string driver;
  if (version != "LBM3D_JOINT_2" || !(in >> driver) || driver != "mpio")
    throw std::runtime_error("unsupported joint checkpoint version or driver");
  storage = case_io::Driver::Mpio;
  if (!(in >> size >> stored >> state.step >> count) || state.step <= 0 ||
      count != ids.size())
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
  case_io::ValidateDriver(storage);
}
void JointRestart::Configure(int id, CaseDefinition& definition) const {
  auto value = state.domains.at(id);
  if (!state.step)
    return;
  definition.initial_condition = [value, path = DomainPath(directory, id),
                                  step = state.step,
                                  archive = storage](InitialStateWriter& w) {
    w.RestoreRaw(step, [&](DistributionFab& data) {
      return checkpoint_blocks::Restore(value, data, path, w.Geom(), step,
                                        archive);
    });
  };
}
void JointSurfacePlan::Publish(MultiRegionDriver const& driver,
                               std::string const& path) {
  JointState next{current.package, driver.Step(), {}};
  std::map<int, LBM3D const*> levels;
  std::vector<MultiRegionDriver::State const*> samples;
  bool const due = window.Due(next.step);
  std::string error;
  try {
    if (next.step != current.step + 1LL)
      throw std::runtime_error("missed joint step");
    for (auto const& s : driver.SynchronizedStates()) {
      if (!current.domains.count(s.id) ||
          !next.domains.emplace(s.id, 0).second ||
          s.level->Step() != next.step || s.level->TimeStep() != dt)
        throw std::runtime_error("unsynchronized joint domain");
      if (!path.empty())
        levels.emplace(s.id, s.level);
    }
    if (next.domains.size() != current.domains.size())
      throw std::runtime_error("incomplete joint domains");
    if (due)
      samples.reserve(walls.size());
    for (auto const& p : walls) {
      auto const& s = driver.RequireRegion(p->region, next.step, dt);
      if (due)
        samples.push_back(&s);
      auto const& data = s.level->DistributionState();
      auto const& geom = s.level->DomainGeometry();
      if (s.velocity != p->region.velocity || !p->grid.SameGrid(data, geom))
        throw std::runtime_error(s.name + " joint layout or frame mismatch");
    }
  } catch (std::exception const& e) {
    error = e.what();
  }
  Agree(Key(next) + path, error);
  auto archive = case_io::Driver::Mpio;
  if (!path.empty()) {
    archive = case_io::OutputDriver();
    case_io::ValidateDriver(archive);
    // Check in agreed domain order, including the background, before
    // recording a frame or reserving a checkpoint for an unusable state.
    for (auto const& [id, level] : levels) {
      auto const check = CheckPhysicalState(*level);
      if (!check.Valid()) {
        std::ostringstream message;
        message << "Refusing joint checkpoint " << path
                << " with invalid physical state in domain=" << id
                << " step=" << next.step
                << " invalid_cells=" << check.invalid_cells;
        if (check.first_located)
          message << " first_invalid=" << check.first_cell[0] << ','
                  << check.first_cell[1] << ',' << check.first_cell[2]
                  << " q=" << check.first_direction;
        throw std::runtime_error(message.str());
      }
    }
  }
  if (due) {
    Wall::CheckFrames(walls, false);
    rows.clear();
    MomentCost cost;
    for (std::size_t i = 0; i < walls.size(); ++i) {
      auto& p = walls[i];
      auto const& s = *samples[i];
      p->frame.Begin();
      rows.push_back(p->sampler.Sample(
          *s.level, p->mask, p->frame, cost, transfer,
          s.velocity == VelocityFrame::CorrectedRelative ? &p->motion : nullptr,
          s.angle));
    }
    sink->Frame(next.step, next.step * dt, rows);
  }
  current = std::move(next);
  saved.clear();
  if (path.empty())
    return;
  if (!case_io::TryCreateArchiveDirectory(path))
    throw std::runtime_error("cannot reserve joint checkpoint " + path);
  amrex::Long extra = 0;
  auto archive_buffer = case_io::HostStorage<char>();
  for (auto [id, level] : levels)
    current.domains.at(id) = checkpoint_blocks::Write(
        *level, DomainPath(path, id), extra, archive_buffer, archive);
  auto meta = Metadata(current);
  current.manifest = Identity(meta);
  auto header = meta + Checkpoint();
  Agree(header, {});
  int failed = 0;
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
