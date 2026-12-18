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
#include <CasePackage.H>
#include <GridLayout.H>
#include <AMReX_ParmParse.H>
namespace lbm3d {
namespace {
// One observation, one complete multi-surface frame, one publication owner.
class SurfaceObserver final : public StepObserver {
public:
  surface::SamplingWindow window;
  std::vector<std::unique_ptr<surface::IntegrationSurfaceSampler>> samplers;
  std::vector<std::unique_ptr<surface::SolidSurface>> walls;
  OutputMask const* mask = nullptr;
  std::unique_ptr<surface::Receiver> sink;
  void Initialize(Levels const& levels) override {
    sink->Prepare(false);
    last = levels.front()->Step();
    views.reserve(samplers.size() + walls.size());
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
    double start = MPI_Wtime();
    views.clear();
    for (auto& sampler : samplers)
      views.push_back(sampler->Sample(levels));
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
      MomentFrame frame;
      for (auto& wall : walls)
        views.push_back(wall->Sample(*levels.back(), *mask, frame, cost,
                                     packing, exchange));
    }
    std::sort(views.begin(), views.end(),
              [](auto a, auto b) { return a.name < b.name; });
    double ready = MPI_Wtime();
    sink->Frame(step, levels.front()->Time(), views);
    envelope += sampled - start;
    sample += ready - start;
    submit += MPI_Wtime() - ready;
    ++frames;
  }
  void BeforeCheckpoint(Levels const&) override {
    double start = MPI_Wtime();
    sink->Flush(last, false);
    checkpoint += MPI_Wtime() - start;
  }
  void Finish(Levels const&) override {
    double begin = MPI_Wtime();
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
                       packing,
                       exchange,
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
  MomentCost cost;
  double checkpoint = 0, upload = 0;
  std::size_t cache_bytes = 0;
  double packing = 0, exchange = 0, envelope = 0, sample = 0, submit = 0;
  int frames = 0;
  int last = -1;
  std::vector<surface::RowView> views;
};
} // namespace
void AttachSurfaces(PreparedDiagnostics& prepared, std::string const& directory,
                    LoadedCasePackage const& package,
                    std::vector<amrex::Geometry> const& geometries,
                    std::vector<GridLayout> const& layouts,
                    CheckpointPlan& checkpoint, bool enabled,
                    bool verify_only) {
  constexpr auto key = "FWH_BOX";
  auto payload = checkpoint.ClaimExtension(
      key, 1, enabled, "surface_sampling with a new output prefix");
  if (!enabled)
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
  auto observer = std::make_unique<SurfaceObserver>();
  observer->mask = &prepared.mask;
  observer->window = window;
  std::vector<surface::QuadSurface> geometry;
  std::map<std::string, std::string> selected;
  std::vector<SurfelBoxData> source;
  std::vector<surface::IntegrationBox> boxes;
  for (auto const& id : names) {
    amrex::ParmParse q("surface_sampling." + id);
    std::string type;
    q.query("type", type);
    if (type == "solid") {
      if (!package.has_surfels ||
          package.surfel_level != int(layouts.size()) - 1)
        throw std::runtime_error("surface_sampling." + id +
                                 " requires finest-level Surfel geometry");
      std::string body;
      q.query("body", body);
      BodyRegion const* region = nullptr;
      if (package.bodies.empty()) {
        if (!body.empty())
          throw std::runtime_error(id +
                                   " anonymous package requires omitting body");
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
      wall->Prepare(geometries.back(), layouts.back().boxes,
                    layouts.back().mapping, prepared.mask, body, source);
      observer->walls.push_back(std::move(wall));
      continue;
    }
    amrex::Vector<double> lo, hi;
    double spacing;
    q.getarr("lower_corner", lo);
    q.getarr("upper_corner", hi);
    q.get("spacing", spacing);
    boxes.emplace_back(id, surface::Point{lo.at(0), lo.at(1), lo.at(2)},
                       surface::Point{hi.at(0), hi.at(1), hi.at(2)}, spacing);
  }
  std::vector<sample_point_detail::PointLevel> grid;
  for (int l = 0; l < int(layouts.size()); ++l)
    grid.push_back({geometries[l], layouts[l].boxes, layouts[l].mapping});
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
  for (auto& box : boxes) {
    geometry.push_back(box.Describe());
    observer->samplers.push_back(
        std::make_unique<surface::IntegrationSurfaceSampler>(
            std::move(box), window, grid, reject));
  }
  std::sort(geometry.begin(), geometry.end(),
            [](auto const& a, auto const& b) { return a.name < b.name; });
  // Open history only after every surface has passed its local support checks.
  observer->sink = surface::MakeSeries(
      path, window, geometries.front().CellSize(0), std::move(geometry),
      checkpoint.StartStep(), checkpoint.Restarting(), payload,
      [&checkpoint, key](std::string text) {
        checkpoint.UpdateExtension(key, std::move(text));
      });
  if (verify_only) {
    observer->sink->Prepare(true);
    return;
  }
  prepared.observers.push_back(std::move(observer));
}
} // namespace lbm3d
