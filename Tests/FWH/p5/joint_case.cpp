// Independent owner for the small, one-level, even-step FP32 archive fixture.
// Nothing in the sampling path depends on this file or the producer's headers.
#include <JointSurfacePlan.H>
#include <InitialStateWriter.H>
#include <GridLayout.H>
#include <BlockArchive.H>
#include <SurfelPackage.H>
#include <StagedTextFile.H>
#include <Moments.H>
#include <CasePackage.H>
#include <filesystem>
#include <AMReX.H>
#include <AMReX_Print.H>
#include <AMReX_ParmParse.H>
#include <iomanip>
#include <sstream>
#include <set>
#include <cstring>
#include <cstdlib>
using namespace lbm3d;
using namespace lbm3d::surface;
namespace {
namespace pd = amrex::ParallelDescriptor;
void Check(bool ok, std::string const& context) {
  if (!ok)
    throw std::runtime_error(context);
}
std::string Text(std::string const& path) {
  amrex::Vector<char> data;
  pd::ReadAndBcastFile(path, data);
  Check(data.size() > 1, path);
  return {data.data(), std::size_t(data.size() - 1)};
}
std::uint64_t Hash(std::string const& text) {
  return case_io::Digest(text.data(), text.size());
}
struct Domain {
  CaseRegion region;
  amrex::BoxArray boxes;
  amrex::DistributionMapping mapping;
  amrex::MultiFab field;
  void Define(amrex::BoxArray const& layout) {
    boxes = layout;
    mapping.define(boxes);
    field.define(boxes, mapping, 4, 0);
  }
  // Even AA clocks store physical directions locally. Independently invert
  // the half-step transverse impulse before offering relative velocities.
  void Decode(int b, std::string const& bytes, bool raw) {
    auto const& box = boxes[b];
    auto size = box.numPts();
    std::vector<double> values(4 * size);
    double omega = raw ? 0. : region.motion.AngularSpeed();
    double t = std::tan((omega + std::asin(omega)) * .5);
    double radial =
        t * omega - omega * omega / (1 + std::sqrt(1 - omega * omega));
    for (amrex::Long a = 0; a < size; ++a) {
      double f[19];
      for (int q = 0; q < 19; ++q) {
        float g;
        std::memcpy(&g, bytes.data() + (q * size + a) * sizeof(float),
                    sizeof(float));
        f[q] = double(g) + double(d3q19::weight_numerators[q]) / 36;
      }
      auto m = ComputeMoments(f, d3q19::cx, d3q19::cy, d3q19::cz);
      auto cell = box.atOffset(a);
      double y = m.uy + radial * (cell[1] + .5 - region.motion.center[1]);
      double z = m.uz + radial * (cell[2] + .5 - region.motion.center[2]);
      values[a] = m.rho;
      values[size + a] = m.ux;
      values[2 * size + a] = (y + t * z) / (1 + t * t);
      values[3 * size + a] = (z - t * y) / (1 + t * t);
    }
    amrex::Gpu::htod_memcpy(field[b].dataPtr(), values.data(),
                            values.size() * sizeof(double));
  }
};
struct Fixture {
  std::map<int, Domain> domains;
  std::uint64_t signature;
  std::vector<RegionGrid> grids;
  bool raw;
  std::vector<int> ids{0};
  Fixture(bool reference) : raw(reference) {
    std::string identity = "joint-even-v1";
    if (std::filesystem::exists("package/2"))
      ids.push_back(2);
    ids.push_back(7);
    for (int id : ids) {
      if (!id)
        continue;
      auto path = "package/" + std::to_string(id);
      auto pkg = ReadCasePackage(path);
      Check(pkg.surfel_level == 1 && pkg.eb_subdivisions == 2,
            "expected refined blade");
      identity += " " + std::to_string(id) + " " + Text(path + "/Manifest");
      if (!domains.count(0))
        domains[0].Define(LevelBoxes(pkg, 0));
      auto& d = domains[id];
      d.Define(LevelBoxes(pkg, 1));
      auto& r = d.region;
      r.id = id;
      r.body = "rotor_" + std::to_string(id);
      r.field_level = r.motion_level = 0;
      r.motion.center = {32., id == 2 ? 24. : 72., 24.};
      r.SetIncrement(id == 2 ? .0625 : .125, id == 2 ? .001 : -.0015, 1.);
      r.velocity = raw ? VelocityFrame::InertialAbsolute
                       : VelocityFrame::CorrectedRelative;
      r.facet_identity = pkg.facet_identity;
      r.support_identity = pkg.support_identity;
      auto valid = [box = d.boxes.minimalBox()](amrex::IntVect const& c) {
        return box.contains(c);
      };
      grids.push_back({r, LevelGeometry(pkg, 1), d.boxes, d.mapping,
                       pkg.eb_subdivisions, valid,
                       ReadRefinedFluidBoxes(path, pkg, 1, d.mapping),
                       ReadRefinedSurfelFacetBoxes(path, pkg, d.mapping)});
    }
    signature = Hash(identity);
  }
  JointState Load(int step) {
    auto dir = "run_" + std::to_string(step);
    JointRestart source(dir, signature, ids);
    auto s = source.State();
    Check(s.step == step && !(step % 2), "invalid joint clock");
    for (auto& [id, d] : domains) {
      case_io::ReadStateArchive(
          case_io::StateStorage::Hdf5Float, s.domains[id],
          dir + "/Domain_" + std::to_string(id), d.field,
          [&](int b) { return d.boxes[b].numPts() * 19 * sizeof(float); },
          [&](int b, std::string const& data) {
            if (id)
              d.Decode(b, data, raw);
          },
          source.StorageDriver());
    }
    return s;
  }
  std::vector<RegionMoments> Views(JointState const& s) {
    std::vector<RegionMoments> views;
    for (auto const& [id, d] : domains)
      if (id)
        views.push_back({id, 0, s.step, 1., double(s.step),
                         d.region.motion.Angle(s.step), d.region.velocity,
                         s.domains.at(id), &d.field});
    return views;
  }
};
// Exercise the core publication boundary on independent periodic levels.
// No sliding flux or rotating-force model is implied by this test.
void Online(std::string const& label, std::string const& mode) {
  Fixture fixture(false);
  std::vector<int> ids;
  for (auto const& item : fixture.domains)
    ids.push_back(item.first);
  bool const to_subfiling = mode == "live-to-subfiling";
  bool const to_mpio = mode == "live-to-mpio";
  if (to_subfiling)
    amrex::ParmParse("io").add("hdf5_driver", std::string("subfiling"));
  std::string restart;
  if (mode == "live-child")
    restart = "state_3";
  else if (mode == "live-first" || to_subfiling)
    restart = "state_1";
  else if (mode == "live-even")
    restart = "state_2";
  else if (to_mpio)
    restart = "legacy_3";
  if (mode == "live-invalid" && pd::MyProc() == 1)
    ids.push_back(0);
  bool const seed = mode == "live-seed";
  auto key =
      seed ? fixture.signature
           : Hash("periodic-v1-0.06-" + std::to_string(fixture.signature));
  JointRestart load(restart, key, ids);
  std::vector<std::unique_ptr<LBM3D>> levels;
  std::vector<RegionStep> regions;
  for (auto& [id, d] : fixture.domains) {
    auto box = d.boxes.minimalBox();
    Check(box.numPts() == d.boxes.numPts(), "expected dense fixture layout");
    amrex::RealBox real(box.smallEnd(0), box.smallEnd(1), box.smallEnd(2),
                        box.bigEnd(0) + 1., box.bigEnd(1) + 1.,
                        box.bigEnd(2) + 1.);
    amrex::Geometry geom(box, real, 0, {1, 1, 1});
    for (auto& g : fixture.grids)
      if (g.region.id == id) {
        auto global = amrex::refine(g.geometry.Domain(), g.subdivisions);
        auto local = amrex::refine(box, g.subdivisions);
        for (auto& block : g.facets)
          for (auto& f : block.facets)
            f.subcell_id = local.index(global.atOffset(f.subcell_id));
        g.geometry = geom;
      }
    CaseDefinition def;
    def.initial_condition = [id, seed](InitialStateWriter& writer) {
      writer.Fill([=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        return Moments{1. + (seed ? .001 * id + .00025 * (j % 32)
                                  : .0001 * id + .00001 * (i % 7)),
                       .001 * id, .0001 * (j % 3), .0001 * (k % 5)};
      });
    };
    load.Configure(id, def);
    levels.push_back(std::make_unique<LBM3D>(.06, lbm3d::PhysicsParameters{},
                                             def, geom,
                                             GridLayout{d.boxes, d.mapping}));
    levels.back()->InitData();
    RegionStep entry{id ? d.region.body : "stationary", levels.back().get(),
                     d.region.motion};
    entry.id = id;
    entry.velocity = d.region.velocity;
    regions.push_back(entry);
  }
  MultiRegionDriver driver(regions);
  if (mode == "live-off") {
    driver.Advance();
    return;
  }
  int const stop = seed ? 4 : 6;
  JointSurfacePlan plan(label, {2, 1, stop}, 1., std::move(fixture.grids),
                        load.State(), load.Extension());
  while (driver.Step() < stop) {
    driver.Advance({}, [&](auto const&) {
      int step = driver.Step();
      std::string path;
      if ((mode == "live-save" && step <= 3) ||
          (mode == "live-stop" && step == 3))
        path = "state_" + std::to_string(step);
      if (seed && step % 2 == 0)
        path = "run_" + std::to_string(step);
      if (to_subfiling && step == 3)
        path = "legacy_3";
      if (to_mpio && step == 4)
        path = "migrated_4";
      // Damage a completed state on one rank. Reject before writing either
      // the non-sample background checkpoint or the sample-step rotor frame.
      if ((mode == "live-bad-base" && step == 1) ||
          (mode == "live-bad-rotor" && step == 2)) {
        path = "rejected_" + std::to_string(step);
        if (pd::MyProc() == 1) {
          auto& solver = step == 1 ? *levels.front() : *levels.back();
          auto& field =
              const_cast<DistributionFab&>(solver.DistributionState());
          field.setVal(Population(-1), 0, 1);
        }
      }
      plan.Publish(driver, path);
      if (mode == "live-stop" && step == 3)
        std::_Exit(47);
    });
  }
  plan.Finish();
}
void Run(std::string const& label, std::string const& mode) {
  if (mode.starts_with("live-"))
    return Online(label, mode);
  bool restart = mode == "resume" || mode == "background" || mode == "stale" ||
                 mode == "broken" || mode == "manifest" || mode == "rotor";
  Fixture owner(mode == "raw");
  JointState initial{owner.signature, 0, {}};
  for (auto const& d : owner.domains)
    initial.domains.emplace(d.first, 0);
  std::string record;
  if (restart) {
    initial = owner.Load(2);
    record = Text("joint.auth");
    if (mode == "manifest")
      initial.manifest ^= 1;
    if (mode == "rotor")
      initial.domains.at(7) ^= 1;
    if (mode == "background")
      initial.domains.at(0) ^= 1;
    if (mode == "stale")
      initial = owner.Load(4);
    if (mode == "broken")
      record.back() ^= 1;
    std::reverse(owner.grids.begin(), owner.grids.end());
  }
  if (mode == "support") {
    auto& g = owner.grids.front();
    std::set<std::array<int, 3>> facet_cells;
    for (auto const& b : g.facets)
      for (auto const& f : b.facets)
        facet_cells.insert(f.surfel_cell);
    g.valid = [cells = std::move(facet_cells)](amrex::IntVect const& c) {
      return cells.count({c[0], c[1], c[2]}) != 0;
    };
  }
  JointSurfacePlan plan(label, {2, 1, 4}, 1., std::move(owner.grids), initial,
                        record);
  // Reauthorize the restored step before sampling into the new archive.
  if (mode == "resume")
    Check(plan.Checkpoint() == record, "changed joint restart authorization");
  for (int step = initial.step + 2; step <= 4; step += 2) {
    auto state = owner.Load(step);
    auto views = owner.Views(state);
    if (restart)
      std::reverse(views.begin(), views.end());
    if (mode == "swap")
      std::swap(views[0].data, views[1].data);
    if (mode == "alias")
      views[1].data = views[0].data;
    if (mode == "phase" && pd::MyProc() == pd::NProcs() - 1)
      views[1].angle += .001;
    if (mode == "clock")
      views[0].step++;
    if (mode == "frame")
      views[0].velocity = VelocityFrame::Unknown;
    if (mode == "missing")
      state.domains.erase(7);
    if (mode == "wrong")
      views[1].state ^= 1;
    if (mode == "overlap") {
      // Different MultiFab objects on the correct shifted rotor layouts
      // share three components of the same allocation, including ghosts.
      auto const& a = *views[0].data;
      auto const& b = *views[1].data;
      amrex::MultiFab shared(a.boxArray(), a.DistributionMap(), 5, 1);
      amrex::MultiFab left(shared, amrex::make_alias, 0, 4);
      amrex::MultiFab right(shared, amrex::make_alias, 1, 4);
      auto const from = a.boxArray()[0];
      auto const to = b.boxArray()[0];
      right.shift(to.smallEnd() - from.smallEnd());
      views[0].data = &left;
      views[1].data = &right;
      plan.Sample(state, views);
      throw std::runtime_error("overlap accepted");
    }
    plan.Sample(state, views);
    if (step == 2 && mode == "parent") {
      auto auth = plan.Checkpoint();
      int failed = 0;
      if (pd::IOProcessor()) {
        StagedTextFile stage;
        failed = !stage.Create("joint.auth.pending") ||
                 !(stage.Stream() << auth) || !stage.Finish("joint.auth");
      }
      pd::ReduceIntMax(failed);
      Check(!failed, "joint extension publication");
    }
  }
  plan.Finish();
}
} // namespace
int main(int argc, char** argv) {
  if (argc != 3)
    return 2;
  std::string label = argv[1], mode = argv[2];
  amrex::Initialize(argc, argv, false);
  int result = 0;
  try {
    Run(label, mode);
  } catch (std::exception const& error) {
    amrex::AllPrint() << "JOINT_REJECT " << error.what() << "\n";
    result = 1;
  }
  amrex::Finalize();
  return result;
}
