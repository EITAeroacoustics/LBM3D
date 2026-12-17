#include "SurfacePlan.H"
#include "Checkpoint.H"
#include "RunDiagnostics.H"
#include <SurfaceSeries.H>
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
  std::unique_ptr<surface::Receiver> sink;
  void Initialize(Levels const& levels) override {
    sink->Prepare(false);
    last = levels.front()->Step();
    views.reserve(samplers.size());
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
    views.clear();
    for (auto& sampler : samplers)
      views.push_back(sampler->Sample(levels));
    sink->Frame(step, levels.front()->Time(), views);
  }
  void BeforeCheckpoint(Levels const&) override { sink->Flush(last, false); }
  void Finish(Levels const&) override { sink->Flush(last, true); }

private:
  int last = -1;
  std::vector<surface::RowView> views;
};
} // namespace
void AttachSurfaces(PreparedDiagnostics& prepared,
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
  std::vector<surface::IntegrationBox> boxes;
  for (auto const& id : names) {
    amrex::ParmParse q("surface_sampling." + id);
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
  auto observer = std::make_unique<SurfaceObserver>();
  observer->window = window;
  std::vector<surface::QuadSurface> geometry;
  for (auto& box : boxes) {
    geometry.push_back(box.Describe());
    observer->samplers.push_back(
        std::make_unique<surface::IntegrationSurfaceSampler>(
            std::move(box), window, grid, reject));
  }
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
