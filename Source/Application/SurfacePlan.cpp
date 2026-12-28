#include "SurfacePlan.H"
#include <SurfaceRows.H>
#include <StepObserver.H>
#include "Checkpoint.H"
#include "RunDiagnostics.H"
#include <SurfaceSeries.H>
#include <SurfelPackagePrivate.H>
#include <SolidSurface.H>
#include <SurfaceSupport.H>
#include <SurfaceSupportArchive.H>
#include <optional>
#include <BodyLookup.H>
#include <GridQuery.H>
#include <algorithm>
#include <set>
#include <map>
#include <cmath>
#include <cstdint>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Utility.H>
#include <IntegrationSurfaceObserver.H>
#include <IntegrationCylinder.H>
#include <AMReX_EB2_IF_Cylinder.H>
#include <CasePackage.H>
#include <MultiRegionDriver.H>
#include <sstream>
#include <filesystem>
#include <iomanip>
#include <AMReX_ParmParse.H>
#include <AMReX_EB2_IF_Plane.H>
#include <AMReX_Print.H>
namespace lbm3d {
namespace {
// One observation, one complete multi-surface frame, one publication owner.
class SurfaceObserver final : public StepObserver {
  CentroidBudget& budget;

public:
  explicit SurfaceObserver(CentroidBudget& cache) : budget(cache) {}
  bool report_storage = false;
  surface::SamplingWindow window;
  // Geometry is constructed walls first, then integration samplers. Bind
  // each producer to its archive slot without changing collective order.
  std::vector<std::size_t> slots;
  std::vector<std::unique_ptr<surface::IntegrationSurfaceSampler>> samplers;
  std::vector<std::unique_ptr<surface::SolidSurface>> walls;
  std::shared_ptr<MomentFrame> const frame = std::make_shared<MomentFrame>();
  surface::WallTransfer transfer;
  struct Rotor {
    CaseRegion region;
    surface::Motion motion;
    LBM3D const* field = nullptr;
    double phase = 0.;
  };
  std::vector<Rotor> rotors;
  int hierarchy_region = 0;
  surface::WallGrid grid;
  OutputMask const* mask = nullptr;

  void Synchronize(Levels const& levels, bool initial) {
    if (rotors.empty())
      return;
    auto const& root = *levels.front();
    std::string error;
    try {
      for (auto& rotor : rotors) {
        auto const& r = rotor.region;
        LBM3D const* field = nullptr;
        if (hierarchy_region) {
          if (Regions() || r.id != hierarchy_region ||
              r.field_level >= int(levels.size()))
            throw std::runtime_error(r.body + " ambiguous hierarchy region");
          field = levels.at(r.field_level);
          if (!field)
            throw std::runtime_error(r.body + " missing hierarchy field");
          rotor.phase = r.motion.Angle(root.Time());
          r.ValidateClock(root.Step(), root.TimeStep(), field->Step(),
                          field->TimeStep(), field->Time(), rotor.phase);
        } else {
          if (!Regions())
            throw std::runtime_error(r.body + " missing region driver");
          auto const& state =
              Regions()->RequireRegion(r, root.Step(), root.TimeStep());
          if (state.velocity != r.velocity)
            throw std::runtime_error(r.body + " velocity frame mismatch");
          field = state.level;
          rotor.phase = state.angle;
        }
        if (initial) {
          auto const& layout = field->DistributionState();
          auto const& geom = field->DomainGeometry();
          if (!grid.SameGrid(layout, geom))
            throw std::runtime_error(r.body +
                                     " sampling grid or partition mismatch");
          rotor.field = field;
        } else if (rotor.field != field)
          throw std::runtime_error(r.body +
                                   " region field changed without rebinding");
      }
    } catch (std::exception const& e) {
      error = e.what();
    }
    // No rank may enter halo exchange or I/O after a peer rejects its field.
    int failed = !error.empty();
    amrex::ParallelDescriptor::ReduceIntMax(failed);
    if (failed)
      throw std::runtime_error(
          "surface_sampling region synchronization: " +
          (error.empty() ? std::string("failure on a peer") : error));
  }
  std::unique_ptr<surface::Receiver> sink;
  void Initialize(Levels const& levels) override {
    last = levels.front()->Step();
    Synchronize(levels, true);
    sink->Prepare(false);
    views.resize(slots.size());
    std::size_t next = walls.size();
    for (auto& sampler : samplers) {
      sampler->Initialize(levels, report_storage);
      sampler->BindRows(
          [&](surface::RowView view) { views.at(slots.at(next++)) = view; });
    }
    AMREX_ALWAYS_ASSERT(next == slots.size());
  }
  void AfterStep(Levels const& levels) override {
    int step = levels.front()->Step();
    if (step != last + 1)
      throw std::runtime_error("surface_sampling discontinuous coarse step");
    last = step;
    if (!window.Due(step))
      return;
    Synchronize(levels, false);
    bool const measure = report_storage || !walls.empty();
    double start = measure ? amrex::second() : 0.;
    double const time = levels.front()->Time();
    for (auto& batch : samplers)
      batch->Sample(*levels.at(batch->Level()), time);
    double sampled = measure ? amrex::second() : 0.;
    if (!walls.empty())
      SampleWalls(*levels.back(), sampled);
    double ready = measure ? amrex::second() : 0.;
    sink->Frame(step, time, views);
    if (measure) {
      envelope += sampled - start;
      sample += ready - start;
      submit += amrex::second() - ready;
    }
    ++frames;
  }
  void BeforeCheckpoint(Levels const& levels) override {
    if (last != levels.front()->Step())
      throw std::runtime_error(
          "surface_sampling checkpoint precedes observation");
    double start = amrex::second();
    Synchronize(levels, false);
    sink->Flush(last, false);
    checkpoint += amrex::second() - start;
  }
  void Finish(Levels const& levels) override {
    if (last != levels.front()->Step())
      throw std::runtime_error("surface_sampling final step not observed");
    double begin = amrex::second();
    Synchronize(levels, false);
    sink->Flush(last, true);
    if ((!report_storage && walls.empty()) || !frames)
      return;
    // Report local accumulated durations without a barrier on each sample.
    double finish = amrex::second() - begin;
    constexpr char const* labels[] = {
        "shell", "halo",   "reconstruct", "pack",   "exchange",
        "box",   "sample", "submit",      "finish", "checkpoint",
        "total", "upload", "cache_bytes"};
    double totals[] = {cost.shell,
                       cost.halo,
                       cost.reconstruction,
                       transfer.packing,
                       transfer.exchange,
                       envelope,
                       sample,
                       submit,
                       finish,
                       checkpoint,
                       sample + submit + finish + checkpoint,
                       upload,
                       double(cache_bytes)};
    constexpr int count = std::size(labels);
    static_assert(std::size(totals) == count);
    namespace pd = amrex::ParallelDescriptor;
    double high[count];
    std::copy_n(totals, count, high);
    int const root = pd::IOProcessorNumber();
    pd::ReduceRealMax(high, count, root);
    pd::ReduceRealSum(totals, count, root);
    if (pd::IOProcessor()) {
      amrex::Print out;
      out << "FWH_COST frames=" << frames;
      for (int i = 0; i < count; ++i)
        out << " " << labels[i] << "_max=" << high[i] << " " << labels[i]
            << "_mean=" << totals[i] / pd::NProcs();
      out << "\n";
    }
  }

private:
  void SampleWalls(LBM3D const& finest, double started) {
    if (!frames) {
      cache_bytes = surface::SolidSurface::CacheWalls(walls, budget, *mask);
      upload = amrex::second() - started;
    }
    frame->Begin();
    for (std::size_t i = 0; i < walls.size(); ++i) {
      auto r = rotors.empty() ? nullptr : &rotors.at(i);
      auto relative =
          r && r->region.velocity == VelocityFrame::CorrectedRelative;
      views[slots[i]] = walls[i]->Sample(
          r ? *r->field : finest, *mask, *frame, cost, transfer,
          relative ? &r->motion : nullptr, r ? r->phase : 0.);
    }
  }

  MomentCost cost;
  double checkpoint = 0, upload = 0;
  std::size_t cache_bytes = 0;
  double envelope = 0, sample = 0, submit = 0;
  int frames = 0;
  int last = -1;
  std::vector<surface::RowView> views;
};

long double PayloadBytes(std::int64_t frames, long double geometry,
                         long double per_frame) {
  return frames ? geometry + per_frame * frames : 0.L;
}

// A resumed series copies the authorized prefix into the new archive.
// This lower bound excludes HDF5 metadata and XML, which vary by build.
void ReportSampling(std::string const& path, surface::SamplingWindow window,
                    int start, int stop, bool bounded,
                    std::vector<surface::QuadSurface> const& surfaces) {
  auto prefix = window.Through(start), total = window.Through(stop);
  surface::ArchiveSize size;
  for (auto const& s : surfaces)
    if (!size.Add(s.panels, s.nodes, bool(s.polygons)))
      throw std::runtime_error(s.name + " exceeds surface archive limits");
  // With only a wall limit the clock ceiling is not a scheduled stop.
  // A resumed run copies its prefix and advances once before the first poll.
  auto const required =
      bounded || start == stop ? total : window.Through(start + 1);
  auto const minimum = size.Minimum(required);
  if (minimum < 0)
    throw std::runtime_error("surface_sampling.output " + path +
                             " exceeds signed file offset range");
  auto const bytes = PayloadBytes(total, size.geometry, size.frame);
  auto const required_bytes = PayloadBytes(required, size.geometry, size.frame);
  namespace fs = std::filesystem;
  amrex::Long available = -1;
  if (amrex::ParallelDescriptor::IOProcessor()) {
    std::error_code ec;
    auto folder = fs::absolute(path, ec).parent_path();
    while (!ec && !folder.empty() && !fs::exists(folder, ec) &&
           folder != folder.parent_path())
      folder = folder.parent_path();
    if (!ec) {
      auto capacity = fs::space(folder, ec);
      if (!ec && capacity.available != std::uintmax_t(-1))
        available = std::min<std::uintmax_t>(capacity.available, size.limit);
    }
  }
  amrex::ParallelDescriptor::Bcast(
      &available, 1, amrex::ParallelDescriptor::IOProcessorNumber());
  std::ostringstream out;
  out << "FWH_WINDOW new_frames=" << total - prefix
      << " prefix_frames=" << prefix;
  if (total > prefix)
    out << " first_step=" << window.Step(prefix)
        << " last_step=" << window.Step(total - 1);
  else
    out << " WARNING no new samples in this run";
  out << std::fixed << std::setprecision(0)
      << " archive_payload_bytes=" << bytes << " available_bytes=" << available
      << " (excludes XML and metadata)";
  if (!bounded)
    out << " clock_upper_bound=1 required_payload_bytes=" << required_bytes;
  out << " minimum_image_bytes=" << minimum;
  if (available < 0)
    out << " WARNING free space unknown";
  amrex::Print() << out.str() << "\n";
  if (available >= 0 && minimum > available && stop > start)
    throw std::runtime_error("surface_sampling.output " + path +
                             " insufficient disk space: " + out.str());
}

struct Envelope {
  int layer;
  bool cylinder;
  int axis;
  double radius, length;
  surface::Point lo, hi, dx;
  surface::QuadSurface face;
};

Envelope DescribeEnvelope(std::string const& id, amrex::ParmParse& q,
                          std::vector<PointLevel> const& grid) {
  std::string shape;
  q.get("shape", shape);
  bool cylinder = shape == "cylinder";
  auto point = [&](char const* key) {
    amrex::Vector<double> v;
    q.getarr(key, v);
    return surface::Point{v.at(0), v.at(1), v.at(2)};
  };
  int axis = 0;
  double radius = 0, length = 0;
  surface::Point lo{}, hi{}, center{}, anchor{};
  if (cylinder) {
    q.get("axis", axis);
    q.get("radius", radius);
    q.get("length", length);
    center = point("center");
    for (int k = 0; k < 3; ++k) {
      double offset = k == axis ? .5 * length : radius;
      lo[k] = center[k] - offset;
      hi[k] = center[k] + offset;
    }
    anchor = center;
    anchor[(axis + 1) % 3] += radius;
  } else {
    anchor = lo = point("lower_corner");
    hi = point("upper_corner");
  }
  int layer = surface::IntegrationSurfaceSampler::SurfaceLevel(grid, anchor);
  if (layer < 0)
    throw std::runtime_error(id + " outside grid");
  auto const& g = grid[layer].geometry;
  surface::Point origin{}, dx{};
  for (int k = 0; k < 3; ++k) {
    if (!(lo[k] >= g.ProbLo(k) && hi[k] <= g.ProbHi(k) && hi[k] > lo[k]))
      throw std::runtime_error(id + " invalid extent or outside grid");
    origin[k] = g.ProbLo(k);
    dx[k] = g.CellSize(k);
  }
  // Test the cell midpoint against the requested EB2 plane in local
  // coordinates. Equal distances select the higher grid face.
  auto snap = [](int a, double fraction) {
    amrex::RealArray point{}, normal{}, midpoint{};
    point[a] = fraction;
    normal[a] = 1.;
    midpoint[a] = .5;
    return amrex::EB2::PlaneIF(point, normal)(midpoint) <= 0.;
  };
  // For the unit cylinder F(t d) = t^2 |d|^2 - 1. Intersect each
  // transverse ray once analytically, then scale the concentric rings.
  auto project = [axis](double u, double v) {
    amrex::RealArray d{};
    d[(axis + 1) % 3] = u;
    d[(axis + 2) % 3] = v;
    return 1. / std::sqrt(1. + amrex::EB2::CylinderIF(
                                   1., axis, amrex::RealArray{}, true)(d));
  };
  auto face = cylinder
                  ? surface::Cylinder(id, center, axis, radius, length, origin,
                                      dx, layer, snap, project)
                  : surface::IntegrationBox(id, lo, hi, origin, dx, layer, snap)
                        .Describe();
  return {layer, cylinder, axis, radius, length, lo, hi, dx, std::move(face)};
}
} // namespace

SurfaceHints SurfacePlacement(LoadedCasePackage const& package) {
  SurfaceHints hints;
  amrex::ParmParse pp("surface_sampling");
  if (!pp.contains("output") || !package.regions.empty())
    return hints;
  std::vector<PointLevel> grid;
  for (int l = 0; l < LevelCount(package); ++l)
    grid.push_back({LevelGeometry(package, l), LevelBoxes(package, l), {}});
  amrex::Vector<std::string> names;
  pp.getarr("names", names);
  int const ranks = amrex::ParallelDescriptor::NProcs();
  if (ranks > 1)
    hints.resize(LevelCount(package));
  grid::Hits hits;
  for (auto const& id : names) {
    amrex::ParmParse q("surface_sampling." + id);
    std::string type;
    q.query("type", type);
    if (type == "solid")
      continue;
    auto const envelope = DescribeEnvelope(id, q, grid);
    // A single owner still validates every envelope, but needs no cut hints.
    if (ranks == 1)
      continue;
    auto const level = envelope.layer;
    auto const& boxes = grid[level].boxes;
    auto const& g = grid[level].geometry;
    auto const& face = envelope.face;
    // Stratify by archive owner. Bound preflight work by the number of
    // boxes and ranks, even when a surface has many more panels.
    auto const quota = 1 + (boxes.size() - 1) / ranks;
    for (int r = 0; r < ranks; ++r) {
      auto const rows = surface::SurfaceRows::ForRank(face.panels, r, ranks);
      std::int64_t const first = rows.first, end = rows.end;
      if (first == end)
        continue;
      auto stride = 1 + (end - first - 1) / quota;
      for (auto j = first; j < end; j += stride) {
        auto n = std::min(stride, end - j);
        auto x = face.panel(j + n / 2).center;
        grid::Intersections(boxes, surface::PanelSupport(g, x), hits);
        for (auto const& hit : hits)
          hints[level].push_back(
              {hit.first, r, double(n) * hit.second.numPts() / 8});
      }
    }
  }
  return hints;
}

void AttachSurfaces(PreparedDiagnostics& prepared, std::string const& directory,
                    LoadedCasePackage const& package,
                    std::vector<PointLevel> const& grid,
                    CheckpointPlan& checkpoint, SurfaceRun run,
                    MultiRegionDriver const* regions) {
  constexpr auto key = "FWH_BOX";
  auto payload = checkpoint.ClaimExtension(
      key, 1, run.enabled, "surface_sampling with a new output prefix");
  if (!run.enabled) {
    prepared.sampling_capacity = prepared.probes.PlannedStorage();
    if (!prepared.probes.groups.empty())
      prepared.sampling_capacity.CheckCapacity(prepared.probes.report_storage);
    return;
  }
  if (package.has_surfels && !prepared.mask.Enabled())
    throw std::logic_error("surface_sampling requires EB2 support mask");
  amrex::ParmParse pp("surface_sampling");
  amrex::Vector<std::string> names;
  std::string path;
  surface::SamplingWindow window;
  pp.get("output", path);
  pp.get("interval_steps", window.interval);
  pp.get("start_step", window.begin);
  bool const bounded = pp.query("end_step", window.end) || run.known_end;
  if (!window.Valid())
    throw std::invalid_argument("invalid surface_sampling window");
  pp.getarr("names", names);
  bool const moving = !package.regions.empty();
  auto observer = std::make_unique<SurfaceObserver>(prepared.centroid_budget);
  if (!moving && (regions || package.hierarchy_region))
    throw std::runtime_error(directory +
                             " missing explicit case region metadata");
  if (moving) {
    // A hierarchy checkpoint contains its own levels, never the independent
    // AA states of a different driver. Never authorize those with this token.
    if (regions && (checkpoint.WritesState() || checkpoint.Restarting()))
      throw std::runtime_error(
          directory +
          " external region fields require their own joint checkpoint");
    ValidateCaseRegions(package.regions, grid.front().geometry.CellSize(0));
    if (bool(package.hierarchy_region) == bool(regions) ||
        (package.hierarchy_region && package.regions.size() != 1))
      throw std::runtime_error(
          directory + " surface_sampling requires one explicit region owner");
    if (regions)
      observer->BindRegions(*regions);
    observer->hierarchy_region = package.hierarchy_region;
    observer->grid = {grid.back().geometry, grid.back().boxes,
                      grid.back().mapping};
  }
  observer->mask = &prepared.mask;
  observer->window = window;
  std::vector<surface::QuadSurface> geometry;
  std::map<std::string, std::string> selected;
  std::vector<int> fixed_needed;
  std::vector<std::vector<FacetProjection>> projections;
  std::vector<SurfelBoxData> source;
  // Ranges keep the original box and facet order without copying vertices
  // for unselected bodies. All walls still see the full occluding geometry.
  struct FacetRange {
    std::size_t block, first, end;
  };
  std::vector<std::vector<FacetRange>> facets_by_body;
  std::map<std::string, std::string> envelopes;
  std::vector<std::pair<int, surface::QuadSurface>> fixed;
  for (auto const& id : names) {
    amrex::ParmParse q("surface_sampling." + id);
    std::string type;
    q.query("type", type);
    if (moving && type != "solid")
      throw std::runtime_error("surface_sampling." + id +
                               " cannot mix fixed and rotating surfaces");
    if (type == "solid") {
      std::string body;
      q.query("body", body);
      if (!package.has_surfels || package.surfel_level != int(grid.size()) - 1)
        throw std::runtime_error(
            "surface_sampling." + id +
            " requires finest-level Surfel geometry package=" + directory +
            " body=" + body + " level=" + std::to_string(package.surfel_level));
      CaseRegion const* rotor = nullptr;
      if (moving) {
        auto context = directory + " surface_sampling." + id + " body=" + body;
        for (auto const& r : package.regions)
          if (r.body == body)
            rotor = &r;
        if (!rotor)
          throw std::runtime_error(context + " unknown moving body");
        auto const& r = *rotor;
        context += " region=" + std::to_string(r.id) +
                   " level=" + std::to_string(r.field_level);
        if (!surface::ValidWallRegion(r, body) ||
            r.field_level != package.surfel_level ||
            (package.hierarchy_region && r.id != package.hierarchy_region))
          throw std::runtime_error(context +
                                   " invalid P5 region, axis or level");
        if (!surface::HasWallIdentities(r) ||
            r.facet_identity != package.facet_identity ||
            r.support_identity != package.support_identity)
          throw std::runtime_error(
              context + " missing or mismatched facet/support identity");
        if (!surface::ValidWallVelocity(r))
          throw std::runtime_error(context +
                                   " missing corrected physical velocity");
        if (package.bodies.empty() && package.regions.size() != 1)
          throw std::runtime_error(context + " ambiguous anonymous geometry");
        if (regions) {
          int invalid = 0;
          try {
            auto const& state = regions->RequireRegion(
                r, checkpoint.StartStep(), grid.front().geometry.CellSize(0));
            auto const& field = state.level->DistributionState();
            invalid = state.velocity != r.velocity ||
                      !observer->grid.SamePartition(field);
          } catch (std::exception const&) {
            invalid = 1;
          }
          amrex::ParallelDescriptor::ReduceIntMax(invalid);
          if (invalid)
            throw std::runtime_error(
                context +
                " invalid region field, clock, partition or velocity");
        }
      }
      std::size_t body_index = 0;
      if (package.bodies.empty()) {
        if (!rotor && !body.empty() && !(id == "solid" && body == "solid"))
          throw std::runtime_error(id +
                                   " anonymous package requires omitting body "
                                   "or using surface_sampling.bodies = solid");
        if (!rotor)
          body = "fixed_body";
      } else {
        auto const it =
            std::lower_bound(package.bodies.begin(), package.bodies.end(), body,
                             [](BodyRegion const& b, auto const& name) {
                               return b.name < name;
                             });
        if (it == package.bodies.end() || it->name != body)
          throw std::runtime_error("surface_sampling." + id +
                                   " missing or unknown body " + body);
        body_index = it - package.bodies.begin();
      }
      if (!selected.emplace(body, id).second)
        throw std::runtime_error("duplicate surface_sampling body " + body +
                                 " surfaces " + selected.at(body) + " and " +
                                 id);
      bool const multi = package.bodies.size() > 1;
      // The fixed single body uses the native stencil and facet order.
      bool const archived = !multi && !moving && package.has_native_support;
      bool const share = archived && run.native;
      bool const take_geometry = !multi && !moving && !run.native;
      std::optional<std::vector<SurfaceStencil>> support;
      if (selected.size() == 1) {
        auto const& finest = grid.back();
        auto const& domain = finest.geometry.Domain();
        int const n = package.eb_subdivisions;
        auto const fine = surface::CheckedSubcellDomain(domain, n);
        case_io::RecordLayout const partition(finest.mapping);
        source =
            case_io::ReadRefinedSurfelFacetBoxes(directory, package, partition);
        grid::BodyLookup lookup(package.bodies);
        int invalid = !lookup.IsDisjoint();
        projections.resize(multi ? package.bodies.size() : 1);
        if (multi)
          facets_by_body.resize(package.bodies.size());
        for (std::size_t b = 0; b < source.size() && !invalid; ++b) {
          auto const& block = source[b];
          std::set<std::uint64_t> seen;
          for (std::size_t i = 0; i < block.facets.size(); ++i) {
            auto const& facet = block.facets[i];
            auto cell = amrex::IntVect(facet.surfel_cell);
            auto sub = facet.subcell_id;
            int const owner = multi ? lookup.Find(cell) : 0;
            if (owner < 0 ||
                (package.bodies.size() == 1 &&
                 !package.bodies.front().support.contains(cell)) ||
                !finest.boxes[block.box_id].contains(cell) ||
                sub >= std::uint64_t(fine.numPts()) ||
                amrex::coarsen(fine.atOffset(sub), n) != cell ||
                !seen.insert(sub).second ||
                FacetGeometryError(facet, &projections[owner].emplace_back())) {
              invalid = 1;
              break;
            }
            if (multi) {
              auto& ranges = facets_by_body[owner];
              if (!ranges.empty() && ranges.back().block == b &&
                  ranges.back().end == i)
                ++ranges.back().end;
              else
                ranges.push_back({b, i, i + 1});
            }
          }
        }
        amrex::ParallelDescriptor::ReduceIntMax(invalid);
        if (invalid)
          throw std::runtime_error(
              "invalid solid facet identity, ownership, normal or geometry: " +
              id);
        if (archived) {
          // Validate the full partition first. Only standalone FW-H drops
          // empty blocks, always keeping stencils and facets aligned.
          support = case_io::ReadSurfaceSupport(directory, package.surfel_level,
                                                finest.geometry, finest.boxes,
                                                partition, source);
          if (!share)
            std::erase_if(*support,
                          [](auto const& t) { return t.starts.size() == 1; });
        }
      }
      std::vector<SurfelBoxData> local;
      if (share) {
        local = std::move(source);
      } else if (facets_by_body.empty()) {
        for (auto& box : source)
          if (!box.facets.empty())
            local.push_back(take_geometry ? std::move(box) : box);
      } else {
        for (auto const& range : facets_by_body[body_index]) {
          auto const& box = source[range.block];
          if (local.empty() || local.back().box_id != box.box_id)
            local.push_back({box.box_id, {}, {}});
          auto& facets = local.back().facets;
          facets.insert(facets.end(), box.facets.begin() + range.first,
                        box.facets.begin() + range.end);
        }
      }
      auto wall = std::make_unique<surface::SolidSurface>(
          id, package.surfel_level, std::move(local),
          std::move(projections[body_index]));
      geometry.push_back(wall->Describe(body, grid.back().geometry.Domain()));
      if (rotor) {
        auto& out = geometry.back();
        auto const& m = rotor->motion;
        out.motion = {body,        m.center, m.axis, m.AngularSpeed(),
                      m.Angle(0.), 0.};
        std::ostringstream identity;
        identity << "visible-affine-r3-v1 " << rotor->field_level << " "
                 << rotor->motion_level << " " << int(rotor->velocity) << " "
                 << rotor->facet_identity << " " << rotor->support_identity;
        out.region_binding = identity.str();
        observer->rotors.push_back({*rotor, out.motion});
      }
      wall->Prepare(grid.back().geometry, grid.back().boxes,
                    grid.back().mapping, prepared.mask, body,
                    take_geometry || share ? nullptr : &source,
                    rotor ? SupportSearch::VisibleThreeCellRetry
                          : SupportSearch::Standard,
                    moving ? nullptr : &fixed_needed, std::move(support),
                    share ? run.native : nullptr);
      if (share && !checkpoint.Restarting())
        (*run.native)->wall_frame = observer->frame;
      observer->walls.push_back(std::move(wall));
      continue;
    }
    auto envelope = DescribeEnvelope(id, q, grid);
    auto& [layer, cylinder, axis, radius, length, lo, hi, dx, face] = envelope;
    fixed.emplace_back(layer, std::move(face));
    auto const& box = fixed.back().second;
    std::ostringstream identity;
    identity << std::setprecision(17) << box.region_binding;
    for (int d = 0; d < 3; ++d)
      identity << " " << box.lower[d] << " " << box.upper[d];
    auto prior = envelopes.emplace(identity.str(), id);
    if (!prior.second)
      amrex::Print() << "FWH WARNING " << id << " coincides with "
                     << prior.first->second << " after alignment\n";
    std::ostringstream report;
    report.precision(17);
    report << (cylinder ? "FWH_CYLINDER " : "FWH_BOX ") << id
           << " level=" << layer;
    report << " panels=" << box.panels << " cell_width=" << dx[0]
           << " requested_lower=" << lo[0] << "," << lo[1] << "," << lo[2]
           << " requested_upper=" << hi[0] << "," << hi[1] << "," << hi[2];
    if (cylinder)
      report << " axis=" << "xyz"[axis] << " radius=" << radius
             << " requested_length=" << length
             << " actual_length=" << box.upper[axis] - box.lower[axis];
    for (bool high : {false, true}) {
      report << (high ? " upper_corner=" : " lower_corner=");
      for (int a = 0; a < 3; ++a)
        report << (a ? "," : "") << (high ? box.upper[a] : box.lower[a]);
    }
    amrex::Print() << report.str() << "\n";
  }
  // Reuse the last L0 block's clipped sponge patches during support binding.
  auto const& sponge = package.sponge_layout.boxes;
  int sponge_block = -1;
  grid::Hits patches;
  auto reject = [&](int l, int id, amrex::IntVect const& iv) -> std::string {
    if (l == 0 && !sponge.empty()) {
      if (sponge_block != id) {
        grid::Intersections(sponge, grid[l].boxes[id], patches);
        sponge_block = id;
      }
      for (auto const& patch : patches)
        if (patch.second.contains(iv))
          return "sponge";
    }
    auto const offset = grid[l].boxes[id].index(iv);
    if (auto const* entry = prepared.mask.Find(l, id, offset))
      return entry->fraction == 0 ? "solid" : "cut";
    return {};
  };
  if (run.native && !*run.native && !selected.empty()) {
    *run.native = std::make_shared<SurfaceSamplingPlan>();
    (*run.native)->facets = std::move(source);
  }
  using Sampler = surface::IntegrationSurfaceSampler;
  for (auto const& entry : fixed)
    geometry.push_back(entry.second);
  auto const frames =
      window.Through(run.stop) - window.Through(checkpoint.StartStep());
  // Release the transient pinned support marks before any envelope borrows
  // probe slots or allocates its persistent pinned receive/download buffer.
  observer->report_storage = run.report_storage;
  if (!moving && !observer->walls.empty())
    surface::SolidSurface::ShareFixedGrid(observer->walls, grid.back().boxes,
                                          grid.back().mapping,
                                          std::move(fixed_needed));
  if (!observer->walls.empty()) {
    // Fixed walls already share one union. Moving walls replace each
    // other's field in the same workspace, so their peaks do not add.
    std::size_t peak = 0;
    for (auto const& wall : observer->walls)
      peak = std::max(peak, wall->ShellCells());
    observer->frame->PlanStorage(peak, frames > 0,
                                 run.report_storage || run.verify_only);
  }
  observer->samplers = Sampler::Prepare(fixed, window, grid, reject, frames,
                                        prepared.probes.inputs);
  // Probe slot aliases are known only after the surface plans finish.
  // Combine allocations on this rank before taking any cross-rank maximum.
  surface::SurfaceStorage storage;
  storage.retained = prepared.probes.PlannedStorage();
  for (auto const& sampler : observer->samplers)
    storage.retained.Add(sampler->PlannedStorage());
  for (auto const& wall : observer->walls)
    wall->AddStorage(storage, frames > 0, &prepared.mask);
  prepared.centroid_budget.ProtectFrame(storage.shared.Total().device);
  prepared.sampling_capacity = storage.Total(geometry);
  prepared.sampling_capacity.CheckCapacity(run.report_storage ||
                                           run.verify_only);
  std::sort(names.begin(), names.end());
  for (auto const& box : geometry) {
    auto it = std::lower_bound(names.begin(), names.end(), box.name);
    if (it == names.end() || *it != box.name)
      throw std::runtime_error("unbound surface_sampling geometry " + box.name);
    observer->slots.push_back(it - names.begin());
  }
  // Even the latest possible stop precedes the next sample. Release only
  // the envelope producers. The sink still verifies and publishes history.
  if (frames == 0) {
    observer->samplers.clear();
    observer->slots.resize(observer->walls.size());
  }
  std::sort(geometry.begin(), geometry.end(),
            [](auto const& a, auto const& b) { return a.name < b.name; });
  ReportSampling(path, window, checkpoint.StartStep(), run.stop, bounded,
                 geometry);
  // Open history only after every surface has passed its local support checks.
  observer->sink = surface::MakeSeries(
      path, window, grid.front().geometry.CellSize(0), std::move(geometry),
      checkpoint.StartStep(), checkpoint.Restarting(), payload,
      [&checkpoint, key](std::string text) {
        checkpoint.UpdateExtension(key, std::move(text));
      },
      run.report_storage);
  if (run.verify_only) {
    observer->sink->Prepare(true);
    return;
  }
  prepared.observers.push_back(std::move(observer));
}
} // namespace lbm3d
