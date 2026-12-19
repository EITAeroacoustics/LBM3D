#include "SurfacePlan.H"
#include "Checkpoint.H"
#include "RunDiagnostics.H"
#include <SurfaceSeries.H>
#include <SurfelPackage.H>
#include <SolidSurface.H>
#include <set>
#include <map>
#include <cmath>
#include <AMReX_ParallelDescriptor.H>
#include <IntegrationSurfaceObserver.H>
#include <IntegrationCylinder.H>
#include <AMReX_EB2_IF_Cylinder.H>
#include <CasePackage.H>
#include <GridLayout.H>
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
public:
  surface::SamplingWindow window;
  // Geometry is constructed walls first, then integration samplers. Bind
  // each producer to its archive slot without changing collective order.
  std::vector<std::size_t> slots;
  std::vector<std::unique_ptr<surface::IntegrationSurfaceSampler>> samplers;
  std::vector<std::unique_ptr<surface::SolidSurface>> walls;
  surface::WallTransfer transfer;
  struct Rotor {
    CaseRegion region;
    surface::Motion motion;
    LBM3D const* field = nullptr;
    double phase = 0.;
  };
  std::vector<Rotor> rotors;
  int hierarchy_region = 0;
  amrex::BoxArray boxes;
  amrex::DistributionMapping mapping;
  amrex::Geometry geometry;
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
          if (layout.boxArray() != boxes ||
              layout.DistributionMap() != mapping ||
              geom.Domain() != geometry.Domain() ||
              !std::equal(geom.ProbLo(), geom.ProbLo() + 3,
                          geometry.ProbLo()) ||
              !std::equal(geom.ProbHi(), geom.ProbHi() + 3, geometry.ProbHi()))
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
    for (auto& sampler : samplers)
      sampler->Initialize(levels);
  }
  void AfterStep(Levels const& levels) override {
    int step = levels.front()->Step();
    if (step != last + 1)
      throw std::runtime_error("surface_sampling discontinuous coarse step");
    last = step;
    if (!window.Due(step))
      return;
    Synchronize(levels, false);
    double start = MPI_Wtime();
    for (std::size_t i = 0; i < samplers.size(); ++i)
      views[slots[walls.size() + i]] = samplers[i]->Sample(levels);
    double sampled = MPI_Wtime();
    if (!walls.empty()) {
      if (!frames) {
        // Bound residency across all walls on this rank. Leave ample headroom
        // for the solver, temporary shells and the uncached streaming path.
        auto budget = std::min<std::size_t>(
            32u << 20, amrex::Gpu::Device::freeMemAvailable() / 64);
        for (auto& wall : walls)
          cache_bytes += wall->Cache(budget - cache_bytes);
        upload = MPI_Wtime() - sampled;
      }
      frame.Begin();
      for (size_t i = 0; i < walls.size(); ++i) {
        auto r = rotors.empty() ? nullptr : &rotors.at(i);
        auto relative =
            r && r->region.velocity == VelocityFrame::CorrectedRelative;
        views[slots[i]] = walls[i]->Sample(
            r ? *r->field : *levels.back(), *mask, frame, cost, transfer,
            relative ? &r->motion : nullptr, r ? r->phase : 0.);
      }
    }
    double ready = MPI_Wtime();
    sink->Frame(step, levels.front()->Time(), views);
    envelope += sampled - start;
    sample += ready - start;
    submit += MPI_Wtime() - ready;
    ++frames;
  }
  void BeforeCheckpoint(Levels const& levels) override {
    if (last != levels.front()->Step())
      throw std::runtime_error(
          "surface_sampling checkpoint precedes observation");
    double start = MPI_Wtime();
    Synchronize(levels, false);
    sink->Flush(last, false);
    checkpoint += MPI_Wtime() - start;
  }
  void Finish(Levels const& levels) override {
    if (last != levels.front()->Step())
      throw std::runtime_error("surface_sampling final step not observed");
    double begin = MPI_Wtime();
    Synchronize(levels, false);
    sink->Flush(last, true);
    if (walls.empty() || !frames)
      return;
    // Report local accumulated durations without a barrier on each sample.
    double finish = MPI_Wtime() - begin;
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
    double high[count], sum[count];
    auto comm = amrex::ParallelDescriptor::Communicator();
    BL_MPI_REQUIRE(
        MPI_Reduce(totals, high, count, MPI_DOUBLE, MPI_MAX, 0, comm));
    BL_MPI_REQUIRE(
        MPI_Reduce(totals, sum, count, MPI_DOUBLE, MPI_SUM, 0, comm));
    if (amrex::ParallelDescriptor::MyProc() == 0) {
      amrex::Print out;
      out << "FWH_COST frames=" << frames;
      for (int i = 0; i < count; ++i)
        out << " " << labels[i] << "_max=" << high[i] << " " << labels[i]
            << "_mean=" << sum[i] / amrex::ParallelDescriptor::NProcs();
      out << "\n";
    }
  }

private:
  MomentFrame frame;
  MomentCost cost;
  double checkpoint = 0, upload = 0;
  std::size_t cache_bytes = 0;
  double envelope = 0, sample = 0, submit = 0;
  int frames = 0;
  int last = -1;
  std::vector<surface::RowView> views;
};
// A resumed series copies the authorized prefix into the new archive.
// This lower bound excludes HDF5 metadata and XML, which vary by build.
void ReportSampling(std::string const& path, surface::SamplingWindow window,
                    int start, int stop,
                    std::vector<surface::QuadSurface> const& surfaces) {
  auto prefix = window.Through(start), total = window.Through(stop);
  long double bytes = 0;
  for (auto const& s : surfaces) {
    auto topology = s.polygons
                        ? 8.L * (s.nodes + 2.L * s.panels) + 32.L * s.panels
                        : 48.L * s.panels;
    bytes += 24.L * s.nodes + topology +
             (64.L + static_cast<long double>(surface::panel_bytes) * total) *
                 s.panels;
  }
  if (!total)
    bytes = 0;
  namespace fs = std::filesystem;
  double available = -1;
  if (amrex::ParallelDescriptor::IOProcessor()) {
    std::error_code ec;
    auto folder = fs::absolute(path, ec).parent_path();
    while (!ec && !folder.empty() && !fs::exists(folder, ec) &&
           folder != folder.parent_path())
      folder = folder.parent_path();
    if (!ec) {
      auto capacity = fs::space(folder, ec);
      if (!ec && capacity.available != std::uintmax_t(-1))
        available = static_cast<double>(capacity.available);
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
  if (available < 0)
    out << " WARNING free space unknown";
  amrex::Print() << out.str() << "\n";
  if (available >= 0 && bytes > available && stop > start)
    throw std::runtime_error("surface_sampling.output " + path +
                             " insufficient disk space: " + out.str());
}
} // namespace
void AttachSurfaces(PreparedDiagnostics& prepared, std::string const& directory,
                    LoadedCasePackage const& package,
                    std::vector<amrex::Geometry> const& geometries,
                    std::vector<GridLayout> const& layouts,
                    CheckpointPlan& checkpoint, SurfaceRun run,
                    MultiRegionDriver const* regions) {
  constexpr auto key = "FWH_BOX";
  auto payload = checkpoint.ClaimExtension(
      key, 1, run.enabled, "surface_sampling with a new output prefix");
  if (!run.enabled)
    return;
  if (package.has_surfels && !prepared.mask.Enabled())
    throw std::logic_error("surface_sampling requires EB2 support mask");
  amrex::ParmParse pp("surface_sampling");
  amrex::Vector<std::string> names;
  std::string path;
  surface::SamplingWindow window;
  pp.get("output", path);
  pp.get("interval_steps", window.interval);
  pp.get("start_step", window.begin);
  pp.query("end_step", window.end);
  pp.getarr("names", names);
  bool const moving = !package.regions.empty();
  auto observer = std::make_unique<SurfaceObserver>();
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
    ValidateCaseRegions(package.regions, geometries.front().CellSize(0));
    if (bool(package.hierarchy_region) == bool(regions) ||
        (package.hierarchy_region && package.regions.size() != 1))
      throw std::runtime_error(
          directory + " surface_sampling requires one explicit region owner");
    if (regions)
      observer->BindRegions(*regions);
    observer->hierarchy_region = package.hierarchy_region;
    observer->boxes = layouts.back().boxes;
    observer->mapping = layouts.back().mapping;
    observer->geometry = geometries.back();
  }
  observer->mask = &prepared.mask;
  observer->window = window;
  std::vector<surface::QuadSurface> geometry;
  std::map<std::string, std::string> selected;
  std::vector<SurfelBoxData> source;
  std::vector<sample_point_detail::PointLevel> grid;
  for (int l = 0; l < int(layouts.size()); ++l)
    grid.push_back({geometries[l], layouts[l].boxes, layouts[l].mapping});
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
      if (!package.has_surfels ||
          package.surfel_level != int(layouts.size()) - 1)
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
        if (body != "rotor_" + std::to_string(r.id) ||
            r.motion.axis != RigidRotation::Point{1., 0., 0.} ||
            r.field_level != package.surfel_level ||
            r.motion_level > r.field_level ||
            (package.hierarchy_region && r.id != package.hierarchy_region))
          throw std::runtime_error(context +
                                   " invalid P5 region, axis or level");
        if (r.facet_identity.empty() || r.support_identity.empty() ||
            r.facet_identity != package.facet_identity ||
            r.support_identity != package.support_identity)
          throw std::runtime_error(
              context + " missing or mismatched facet/support identity");
        if (r.velocity != VelocityFrame::InertialAbsolute &&
            r.velocity != VelocityFrame::CorrectedRelative)
          throw std::runtime_error(context +
                                   " missing corrected physical velocity");
        if (package.bodies.empty() && package.regions.size() != 1)
          throw std::runtime_error(context + " ambiguous anonymous geometry");
        if (regions) {
          int invalid = 0;
          try {
            auto const& state = regions->RequireRegion(
                r, checkpoint.StartStep(), geometries.front().CellSize(0));
            auto const& field = state.level->DistributionState();
            invalid = state.velocity != r.velocity ||
                      field.boxArray() != layouts.back().boxes ||
                      field.DistributionMap() != layouts.back().mapping;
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
      BodyRegion const* region = nullptr;
      if (package.bodies.empty()) {
        if (!rotor && !body.empty() && !(id == "solid" && body == "solid"))
          throw std::runtime_error(id +
                                   " anonymous package requires omitting body "
                                   "or using surface_sampling.bodies = solid");
        if (!rotor)
          body = "fixed_body";
      } else {
        for (auto const& b : package.bodies)
          if (b.name == body)
            region = &b;
        if (!region)
          throw std::runtime_error("surface_sampling." + id +
                                   " missing or unknown body " + body);
      }
      if (!selected.emplace(body, id).second)
        throw std::runtime_error("duplicate surface_sampling body " + body +
                                 " surfaces " + selected.at(body) + " and " +
                                 id);
      if (selected.size() == 1) {
        source = ReadRefinedSurfelFacetBoxes(directory, package,
                                             layouts.back().mapping);
        auto const& domain = geometries.back().Domain();
        int n = package.eb_subdivisions;
        if (n <= 0)
          throw std::runtime_error("invalid solid subdivision");
        auto fine = amrex::refine(domain, n);
        int invalid = 0;
        for (auto const& block : source) {
          std::set<std::uint64_t> seen;
          for (auto const& facet : block.facets) {
            auto cell = amrex::IntVect(facet.surfel_cell);
            auto sub = facet.subcell_id;
            double norm = 0;
            for (auto d : facet.normal)
              norm += d * d;
            int owners = package.bodies.empty() ? 1 : 0;
            for (auto const& b : package.bodies)
              owners += b.support.contains(cell);
            if (owners != 1 ||
                !layouts.back().boxes[block.box_id].contains(cell) ||
                sub >= std::uint64_t(fine.numPts()) ||
                amrex::coarsen(fine.atOffset(sub), n) != cell ||
                !seen.insert(sub).second || !(std::abs(norm - 1) < 2.e-12))
              invalid = 1;
          }
        }
        amrex::ParallelDescriptor::ReduceIntMax(invalid);
        if (invalid)
          throw std::runtime_error(
              "invalid solid facet identity, ownership or normal: " + id);
      }
      std::vector<SurfelBoxData> local;
      for (auto const& box : source) {
        SurfelBoxData part{};
        part.box_id = box.box_id;
        for (auto const& facet : box.facets) {
          auto const& cell = facet.surfel_cell;
          if (!region || region->support.contains(
                             amrex::IntVect(cell[0], cell[1], cell[2])))
            part.facets.push_back(facet);
        }
        if (!part.facets.empty())
          local.push_back(std::move(part));
      }
      auto wall = std::make_unique<surface::SolidSurface>(
          id, package.surfel_level, std::move(local));
      geometry.push_back(wall->Describe(body, geometries.back().Domain()));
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
      wall->Prepare(geometries.back(), layouts.back().boxes,
                    layouts.back().mapping, prepared.mask, body, source,
                    rotor ? SupportSearch::VisibleThreeCellRetry
                          : SupportSearch::Standard);
      observer->walls.push_back(std::move(wall));
      continue;
    }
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
    fixed.emplace_back(
        layer,
        cylinder ? surface::Cylinder(id, center, axis, radius, length, origin,
                                     dx, layer, snap, project)
                 : surface::IntegrationBox(id, lo, hi, origin, dx, layer, snap)
                       .Describe());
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
  auto reject = [&](int l, int id, amrex::IntVect const& iv) -> std::string {
    if (l == 0 && !package.sponge_layout.boxes.empty() &&
        package.sponge_layout.boxes.contains(iv))
      return "sponge";
    auto const& entries = prepared.mask.Entries(l, id);
    auto offset = layouts[l].boxes[id].index(iv);
    auto it =
        std::lower_bound(entries.begin(), entries.end(), offset,
                         [](auto const& e, auto k) { return e.offset < k; });
    if (it != entries.end() && it->offset == offset)
      return it->fraction == 0 ? "solid" : "cut";
    return {};
  };
  for (auto& [layer, box] : fixed) {
    geometry.push_back(box);
    observer->samplers.push_back(
        std::make_unique<surface::IntegrationSurfaceSampler>(
            std::move(box), layer, window, grid, reject));
  }
  if (!moving && observer->walls.size() > 1)
    surface::SolidSurface::ShareFixedGrid(observer->walls, layouts.back().boxes,
                                          layouts.back().mapping);
  std::sort(names.begin(), names.end());
  for (auto const& box : geometry) {
    auto it = std::lower_bound(names.begin(), names.end(), box.name);
    if (it == names.end() || *it != box.name)
      throw std::runtime_error("unbound surface_sampling geometry " + box.name);
    observer->slots.push_back(it - names.begin());
  }
  std::sort(geometry.begin(), geometry.end(),
            [](auto const& a, auto const& b) { return a.name < b.name; });
  ReportSampling(path, window, checkpoint.StartStep(), run.stop, geometry);
  // Open history only after every surface has passed its local support checks.
  observer->sink = surface::MakeSeries(
      path, window, geometries.front().CellSize(0), std::move(geometry),
      checkpoint.StartStep(), checkpoint.Restarting(), payload,
      [&checkpoint, key](std::string text) {
        checkpoint.UpdateExtension(key, std::move(text));
      });
  if (run.verify_only) {
    observer->sink->Prepare(true);
    return;
  }
  prepared.observers.push_back(std::move(observer));
}
} // namespace lbm3d
