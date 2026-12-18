// Independent owner for the small, one-level, even-step FP32 archive fixture.
// Nothing in the sampling path depends on this file or the producer's headers.
#include <JointSurfacePlan.H>
#include <InitialStateWriter.H>
#include <GridLayout.H>
#include <BlockArchive.H>
#include <SurfelPackage.H>
#include <StagedTextFile.H>
#include <Moments.H>
#include <AMReX.H>
#include <AMReX_Print.H>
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
std::string Checked(std::string const& dir, std::string const& marker) {
  auto text = Text(dir + "/Header");
  Check(Text(dir + "/" + marker) == std::to_string(Hash(text)) + "\n",
        "invalid marker " + dir);
  return text;
}
struct Domain {
  CaseRegion region;
  amrex::BoxArray boxes;
  amrex::DistributionMapping mapping;
  amrex::MultiFab field;
  int lo = 0, hi = 0, n = 0;
  double radius = 0;
  void Define(std::istream& input) {
    boxes.readFrom(input);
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
// The original fixture uses V20 records. Do not relax the V23 case reader.
std::vector<SurfelBoxData> Fluid(std::string const& path, Domain const& d) {
  std::vector<SurfelBoxData> blocks;
  case_io::ReadArchive(
      path + "/Surfels", d.mapping, [&](int id, std::string const& bytes) {
        std::istringstream in(bytes);
        std::string version;
        int key, count, links;
        in >> version >> key >> count >> links;
        Check(in && version == "LBM3D_EB2_FLUID_V20" && key == id && !links &&
                  count >= 0 && count <= d.boxes[id].numPts(),
              "invalid fluid header");
        auto& b = blocks.emplace_back();
        b.box_id = id;
        for (int i = 0; i < count; ++i) {
          auto& c = b.fluid_cells.emplace_back();
          for (int& x : c.cell)
            in >> x;
          in >> c.volume;
          for (double& x : c.centroid)
            in >> x;
          Check(in && c.volume >= 0 && c.volume <= 1. &&
                    d.boxes[id].contains(amrex::IntVect(c.cell)),
                "invalid fluid record");
        }
        in >> std::ws;
        Check(in.eof(), "unexpected fluid payload");
      });
  return blocks;
}
struct Fixture {
  std::map<int, Domain> domains;
  std::uint64_t signature;
  std::vector<RegionGrid> grids;
  bool raw;
  Fixture(bool reference) : raw(reference) {
    std::string root = "package";
    auto text = Checked(root, "TransportComplete");
    std::ostringstream config;
    config << std::setprecision(17) << .06 << " 4 1 "
           << Text(root + "/TransportComplete");
    signature = Hash(config.str());
    std::istringstream in(text);
    std::string line;
    for (auto prefix : {"LBM3D_SLIDING_GEOMETRY_3 dimensionless inertial",
                        "levels 1 periodic"}) {
      std::getline(in, line);
      Check(line == prefix, "unsupported fixture geometry");
    }
    std::getline(in, line);
    std::string prefix = "stationary 0 64 96 48 0 0 0 64 96 48 1 ";
    Check(line == prefix + "1" || line == prefix + "2",
          "unsupported domain count");
    int count = line.back() - '0';
    for (int i = 0; i < count; ++i) {
      int parent, id;
      std::string tag, a, b;
      double y, z, turn, step;
      in >> tag >> parent >> id;
      Check(in && tag == "interface" && parent == 0 && id > 0 &&
                !domains.count(id),
            "invalid fixture region");
      auto& d = domains[id];
      in >> d.lo >> d.hi >> y >> z >> d.radius >> turn >> step >> a >> b >> d.n;
      Check(in && d.n == 2 && d.radius > 0 && d.hi > d.lo,
            "unsupported region metadata");
      auto& r = d.region;
      r.id = id;
      r.body = "rotor_" + std::to_string(id);
      r.field_level = r.motion_level = 0;
      r.motion.center = {.5 * (d.lo + d.hi), y, z};
      r.SetIncrement(turn, step, 1.);
      r.velocity = raw ? VelocityFrame::InertialAbsolute
                       : VelocityFrame::CorrectedRelative;
    }
    domains[0].Define(in);
    amrex::Box box({0, 0, 0}, {63, 95, 47});
    amrex::RealBox real({0., 0., 0.}, {64., 96., 48.});
    amrex::Geometry geom(box, real, 0, {1, 1, 1});
    for (auto& [id, d] : domains) {
      if (!id)
        continue;
      d.Define(in);
      amrex::BoxArray section;
      section.readFrom(in);
      auto name = "Domains/" + std::to_string(id);
      auto path = root + "/" + name;
      auto identity = [&](std::string kind) {
        auto value = Text(path + "/" + kind + "/Identity");
        Check(text.find(name + "/" + kind + " " + value) != std::string::npos,
              "detached region geometry");
        return std::to_string(Hash(value));
      };
      d.region.facet_identity = identity("SurfelFacets");
      d.region.support_identity = identity("Surfels");
      auto valid = [ptr = &d](amrex::IntVect const& c) {
        auto const& center = ptr->region.motion.center;
        return c[0] >= ptr->lo && c[0] < ptr->hi &&
               std::hypot(c[1] + .5 - center[1], c[2] + .5 - center[2]) <
                   ptr->radius;
      };
      grids.push_back({d.region, geom, d.boxes, d.mapping, d.n, valid,
                       Fluid(path, d),
                       ReadSurfelFacetBoxes(path, d.boxes, d.mapping)});
    }
  }
  JointState Load(std::string const& dir, int step) {
    auto header = Checked(dir, "Complete");
    std::istringstream in(header);
    std::string tag, driver;
    JointState s{};
    s.manifest = Hash(header);
    double mass;
    in >> tag >> s.package >> driver >> s.step >> mass;
    Check(in && tag == "LBM3D_SI_HDF5_1" && s.package == signature &&
              driver == "mpio" && s.step == step && !(step % 2) && mass > 0,
          "invalid joint header");
    for (auto& [id, d] : domains) {
      int key = -1;
      in >> key >> s.domains[id];
      Check(in && key == id, "missing joint domain");
      case_io::ReadStateArchive(
          case_io::StateStorage::Hdf5Float, case_io::StateDriver::Mpio,
          s.domains[id], dir + "/Domain_" + std::to_string(id), d.field,
          [&](int b) { return d.boxes[b].numPts() * 19 * sizeof(float); },
          [&](int b, std::string const& data) {
            if (id)
              d.Decode(b, data, raw);
          });
    }
    in >> std::ws;
    Check(in.eof(), "unexpected extra states");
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
  auto restart = mode == "live-child"   ? "state_3"
                 : mode == "live-first" ? "state_1"
                 : mode == "live-even"  ? "state_2"
                                        : "";
  if (mode == "live-invalid" && pd::MyProc() == 1)
    ids.push_back(0);
  auto key = Hash("periodic-v1-0.06-" + std::to_string(fixture.signature));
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
    def.initial_condition = [id](InitialStateWriter& writer) {
      writer.Fill([=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        return Moments{1. + .0001 * id + .00001 * (i % 7), .001 * id,
                       .0001 * (j % 3), .0001 * (k % 5)};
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
  JointSurfacePlan plan(label, {2, 1, 6}, 1., std::move(fixture.grids),
                        load.State(), load.Extension());
  while (driver.Step() < 6) {
    driver.Advance({}, [&](auto const&) {
      int step = driver.Step();
      std::string path;
      if ((mode == "live-save" && step <= 3) ||
          (mode == "live-stop" && step == 3))
        path = "state_" + std::to_string(step);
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
    initial = owner.Load("run_2", 2);
    record = Text("joint.auth");
    if (mode == "manifest")
      initial.manifest ^= 1;
    if (mode == "rotor")
      initial.domains.at(7) ^= 1;
    if (mode == "background")
      initial.domains.at(0) ^= 1;
    if (mode == "stale")
      initial = owner.Load("run_4", 4);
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
  for (int step = initial.step + 2; step <= 4; step += 2) {
    auto state = owner.Load(
        (restart ? "child/run_" : "run_") + std::to_string(step), step);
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
