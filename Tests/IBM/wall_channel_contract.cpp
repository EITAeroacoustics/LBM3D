#include "IncidentContract.H"
#include <CasePackage.H>
#include <EbPackage.H>
#include <SurfelPackage.H>
#include <CurvedWall.H>
#include <GridLayout.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <PhysicalPopulations.H>
#include <PhysicalStateDiagnostics.H>
#include <ReflectedLoadProbe.H>
#include <ReflectedTransportCorrection.H>
#include <AMReX.H>
#include <AMReX_ParmParse.H>
#include <AMReX_ParallelDescriptor.H>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <memory>
#include <string>
#include <vector>

namespace {
using namespace lbm3d;
using Cell = case_io::CellIndex;
constexpr int width = 8, columns = width * width;
constexpr Cell origin{124, 116, 124};
bool Interior(Cell const& c) {
  return c[0] >= 124 && c[0] < 132 && c[2] >= 124 && c[2] < 132;
}
void Shift(Cell& c) {
  for (int d = 0; d < 3; ++d) {
    c[d] -= origin[d];
    if (d != 1)
      c[d] = (c[d] + width) % width;
    AMREX_ALWAYS_ASSERT(c[d] >= 0 && c[d] < (d == 1 ? 24 : width));
  }
}

// The central columns of plate.py are translation invariant in x and z.
// Restrict their actual V24 routes and stencils. Extend only the regular
// fluid across the periodic y seam. All route moments are cell relative.
struct Channel {
  double h, lower = 0, upper = 0;
  std::vector<case_io::EbBlock> blocks{1};
  std::vector<SurfelBoxData> fluid{1};
  explicit Channel(std::string const& directory) {
    auto const package = ReadCasePackage(directory);
    auto const& boxes = LevelBoxes(package, 3);
    amrex::DistributionMapping mapping(boxes);
    h = LevelGeometry(package, 3).CellSize(0);
    auto& b = blocks[0];
    b.box_id = 0;
    for (auto& box : ReadEbBlocks(directory, package, mapping)) {
      for (auto& p : box.boundaries)
        if (Interior(p.cell)) {
          Shift(p.cell);
          int const j = p.cell[1];
          AMREX_ALWAYS_ASSERT(
              (j == 8 || j == 15) && std::abs(p.area / (h * h) - 1) < 1.e-12 &&
              std::abs(p.normal[1] - (j == 15 ? -1. : 1.)) < 1.e-12);
          b.boundaries.push_back(p);
        }
      for (auto& s : box.sources)
        if (Interior(s.source)) {
          Shift(s.source);
          for (auto& d : s.directions)
            for (auto& r : d.routes)
              Shift(r.target);
          b.sources.push_back(std::move(s));
        }
      for (auto& g : box.gradients)
        if (Interior(g.source_cell)) {
          Shift(g.source_cell);
          for (auto& n : g.neighbors)
            Shift(n.cell);
          b.gradients.push_back(std::move(g));
        }
    }
    std::array<int, 8> counts{};
    for (auto& box : ReadRefinedFluidBoxes(directory, package, 3, mapping))
      for (auto c : box.fluid_cells)
        if (Interior(c.cell)) {
          Shift(c.cell);
          int const j = c.cell[1];
          AMREX_ALWAYS_ASSERT(j >= 8 && j <= 15);
          ++counts[j - 8];
          if (j == 8 || j == 15) {
            auto& a = j == 8 ? lower : upper;
            double const v = c.volume / (h * h * h);
            AMREX_ALWAYS_ASSERT(v > 0 && v < 1 &&
                                (!a || std::abs(a - v) < 1.e-12));
            a = v;
            for (int d = 0; d < 3; ++d)
              c.centroid[d] -= origin[d] * h;
            AMREX_ALWAYS_ASSERT(std::abs(c.centroid[1] / h -
                                         (j == 8 ? 8 + .5 * a : 16 - .5 * a)) <
                                1.e-12);
          } else
            AMREX_ALWAYS_ASSERT(c.volume == 0);
          fluid[0].fluid_cells.push_back(c);
        }
    for (int n : counts)
      AMREX_ALWAYS_ASSERT(n == columns);
    AMREX_ALWAYS_ASSERT(b.boundaries.size() == 2 * columns);
  }
};

struct Profile {
  int ny;
  double lower, upper;
  AMREX_GPU_HOST_DEVICE double Gap() const { return ny - 8 + lower + upper; }
  AMREX_GPU_HOST_DEVICE double Fraction(int j) const {
    return j == 8 ? lower : j == 15 ? upper : j < 8 || j > 15 ? 1. : 0.;
  }
  AMREX_GPU_HOST_DEVICE double Y(int j) const {
    if (j == 8)
      return Gap() - .5 * lower;
    if (j == 15)
      return .5 * upper;
    return j + .5 + (j < 8 ? ny : 0) - 16 + upper;
  }
};

using Pair = std::array<double, 2>;
Pair drag{}, pressure{};
void Returned(
    lbm3d::detail::BoundaryPlan<ibm::detail::WallReturn::Job> const& plan,
    amrex::Gpu::DeviceVector<double> const& mass) {
  std::vector<ibm::detail::WallReturn::Job> jobs(plan.size());
  std::vector<double> host(mass.size());
  amrex::Gpu::copy(amrex::Gpu::deviceToHost, plan.data(),
                   plan.data() + plan.size(), jobs.begin());
  amrex::Gpu::copy(amrex::Gpu::deviceToHost, mass.begin(), mass.end(),
                   host.begin());
  for (std::size_t i = 0; i < jobs.size(); ++i) {
    int const side = jobs[i].cell[1] >= 15;
    for (int q = 1; q < 19; ++q) {
      double const dm = host[18 * i + q - 1];
      drag[side] -= dm * d3q19::cx[q];
      pressure[side] -= dm * d3q19::cy[q] * (side ? -1 : 1);
    }
  }
}
void Reflected(
    amrex::Geometry const&, std::vector<ibm::ReflectedSourceKey> const& keys,
    amrex::Gpu::DeviceVector<ibm::ReflectedPopulationGpu::LoadMoments> const&
        mass) {
  std::vector<ibm::ReflectedPopulationGpu::LoadMoments> host(keys.size());
  amrex::Gpu::copy(amrex::Gpu::deviceToHost, mass.begin(), mass.end(),
                   host.begin());
  for (std::size_t i = 0; i < keys.size(); ++i) {
    int const side = keys[i].cell[1] >= 15;
    int const q = keys[i].incoming_direction;
    double const m = 2 * host[i].reflected_mass;
    drag[side] += m * d3q19::cx[q];
    pressure[side] += m * d3q19::cy[q] * (side ? -1 : 1);
  }
}

struct Row {
  double rho, mx, normal, span, my;
};
void Run() {
  AMREX_ALWAYS_ASSERT(amrex::ParallelDescriptor::NProcs() == 1);
  std::string directory;
  amrex::ParmParse("package").get("path", directory);
  Channel channel(directory);
  int ny = 24, steps = 1, mode = 0;
  double speed = .04, nu = .08, response = -1;
  PhysicsParameters physics;
  physics.relaxation.cs = 0;
  amrex::ParmParse pp("channel");
  pp.query("ny", ny);
  pp.query("steps", steps);
  pp.query("mode", mode);
  bool shear_test = false;
  pp.query("analytic_shear", shear_test);
  AMREX_ALWAYS_ASSERT(!shear_test ||
                      (mode == 1 && pp.contains("incident_return")));
  bool second = false;
  pp.query("second_sample", second);
  bool kinetic = false;
  pp.query("kinetic_sample", kinetic);
  test::ReturnPlan const* incident_plan = nullptr;
  AMREX_ALWAYS_ASSERT(!kinetic || second);
  pp.query("nu", nu);
  pp.query("speed", speed);
  pp.query("cs", physics.relaxation.cs);
  pp.query("response", response);
  AMREX_ALWAYS_ASSERT(ny >= 24 && steps > 0 && mode >= 0 && mode <= 5 &&
                      nu > 0);
  AMREX_ALWAYS_ASSERT(!kinetic || physics.relaxation.cs == 0);
  Profile const p{ny, channel.lower, channel.upper};
  double const h = channel.h, H = p.Gap(),
               force = (mode == 0 || mode == 3) ? 8 * nu * speed / (H * H) : 0;
  amrex::Box domain(amrex::IntVect(0),
                    amrex::IntVect(width - 1, ny - 1, width - 1));
  amrex::Geometry geometry(
      domain, amrex::RealBox(0., 0., 0., width * h, ny * h, width * h), 0,
      amrex::Array<int, 3>{1, 1, 1});
  amrex::BoxArray boxes(domain);
  GridLayout layout{boxes, amrex::DistributionMapping(boxes)};
  using Wall = ibm::detail::CurvedWall;
  std::unique_ptr<Wall> wall;
  for (auto key : {"contact_return", "coupled", "facet_scatter", "shape",
                   "match", "project_mass", "tangent_normal", "directional",
                   "match_reconstruction"})
    if (pp.contains(key))
      amrex::Abort(std::string("Retired channel option: ") + key);
  if (mode == 5 || pp.contains("wall_law") || pp.contains("incident_return"))
    AMREX_ALWAYS_ASSERT(response == 0 && pp.contains("incident_return"));
  if (response >= 0) {
    std::string law = "spalding", incident;
    pp.get("incident_return", incident);
    pp.query("wall_law", law);
    int filter = (mode == 5 || shear_test) ? 0 : 1, order = 2;
    pp.query("order", order);
    pp.query("filter", filter);
    AMREX_ALWAYS_ASSERT(response == 0 && incident == "j" && order == 2 &&
                        (filter == 0 || filter == 1) &&
                        (law == "spalding" || law == "pge"));
    lbm3d::EbWallParameters parameters;
    parameters.pge = law == "pge";
    wall = std::make_unique<Wall>(channel.blocks, channel.fluid, geometry);
    wall->SelectOuter(channel.blocks, channel.fluid, boxes, layout.mapping, h,
                      parameters);
    wall->TestControls(filter, false);
    test::CheckSpecular();
    test::CheckPressureResponse();
    incident_plan = wall->Return();
    amrex::Print() << "WALL_LAW name=" << law << " transition=spalding\n";
  }
  ibm::ReflectedTransportCorrection correction(
      std::move(channel.blocks), channel.fluid, boxes, layout.mapping, geometry,
      true, std::move(wall));
  CaseDefinition definition;
  definition.uniform_body_force.x = force / h;
  definition.initial_condition = [=](InitialStateWriter& writer) {
    writer.Fill([=] AMREX_GPU_DEVICE(int, int j, int) noexcept {
      double const a = p.Fraction(j), y = p.Y(j),
                   k = 3.14159265358979323846 / H;
      double u = 0;
      if (a > 0) {
        if (mode == 5)
          return Moments{1. + speed * std::cos(k * y) * std::sin(.5 * k * a) /
                                  (.5 * k * a),
                         0., 0., 0.};
        if (mode == 0)
          u = 4 * speed * (y * (H - y) - a * a / 12) / (H * H);
        else if (mode == 1)
          u = speed * std::sin(k * y) * std::sin(.5 * k * a) / (.5 * k * a);
        else if (mode == 2)
          u = speed;
        else {
          // Independent reversing channel solutions. Average the analytic
          // mode over the true fluid interval before equilibrium encoding.
          double const s1 =
              std::sin(k * y) * std::sin(.5 * k * a) / (.5 * k * a);
          if (mode == 3)
            u = speed * (4 * (y * (H - y) - a * a / 12) / (H * H) - 1.6 * s1);
          else {
            double const s3 =
                std::sin(3 * k * y) * std::sin(1.5 * k * a) / (1.5 * k * a);
            u = speed * (s1 - .5 * s3);
          }
        }
      }
      return Moments{1., u, 0., 0.};
    });
  };
  LBM3D solver(nu * h, physics, std::move(definition), geometry,
               std::move(layout));
  solver.InitData();
  correction.Initialize(solver.DistributionState());
  test::reflected_load_probe = Reflected;
  test::return_probe = Returned;
  std::ofstream out("trace.csv"), profiles("profiles.csv"), outer;
  if (second) {
    outer.exceptions(std::ios::failbit | std::ios::badbit);
    outer.open("outer.csv");
    outer << std::setprecision(17) << "step,second_lo,second_hi\n";
  }
  std::ofstream wave;
  if (mode == 5) {
    wave.exceptions(std::ios::failbit | std::ios::badbit);
    wave.open("wave.csv");
    wave << std::setprecision(17) << "step,j,y,alpha,rho,my\n";
  }
  std::ofstream stresses;
  amrex::Gpu::DeviceVector<double> stress;
  double const factor = 1. - .5 / solver.RelaxationTime();
  if (kinetic) {
    stress.resize(4);
    stresses.exceptions(std::ios::failbit | std::ios::badbit);
    stresses.open("stress.csv");
    stresses << std::setprecision(17) << "step,near_lo,near_hi,far_lo,far_hi\n";
  }
  out << std::setprecision(17)
      << "step,tau_lo,tau_hi,p_lo,p_hi,max_ma,min_f,min_rho,mass,mx,normal,"
         "span,cut_lo,cut_hi,sample_lo,sample_hi,force\n";
  profiles << std::setprecision(17) << "step,j,y,alpha,ux\n";
  amrex::Gpu::DeviceVector<Row> rows(ny);
  std::vector<Row> host(ny);
  double const norm = columns * h * h * h;
  for (int step = 0; step <= steps; ++step) {
    drag = {};
    pressure = {};
    if (step) {
      correction.ResetAccumulatedLoad();
      solver.AdvanceOneStep(&correction);
      auto const impulse = correction.AccumulatedLocalBodyImpulse();
      AMREX_ALWAYS_ASSERT(
          std::abs(impulse[0] - drag[0] - drag[1]) < 1.e-12 * norm &&
          std::abs(impulse[1] - pressure[0] + pressure[1]) < 1.e-12 * norm);
    }
    auto const check = ReducePhysicalStateMetrics(solver);
    auto const fields = solver.DistributionState().const_arrays();
    auto const reader = solver.MakePhysicalPopulationReader();
    auto* data = rows.data();
    amrex::ParallelFor(ny, [=] AMREX_GPU_DEVICE(int j) noexcept {
      Row r{};
      for (int k = 0; k < width; ++k)
        for (int i = 0; i < width; ++i) {
          auto const m = reader.ReadMoments(fields[0], 0, i, j, k);
          r.rho += m.rho / columns;
          r.mx += m.rho * m.ux / columns;
          if (mode == 5)
            r.my += m.rho * m.uy / columns;
          r.normal = std::max(r.normal, std::abs(m.uy));
          r.span = std::max(r.span, std::abs(m.uz));
        }
      data[j] = r;
    });
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, rows.begin(), rows.end(),
                     host.begin());
    Row total{};
    auto ux = [&](int j) { return host[j].mx / host[j].rho; };
    for (int j = 0; j < ny; ++j) {
      double const a = p.Fraction(j);
      if (a == 0)
        continue;
      auto const& r = host[j];
      if (mode == 5)
        wave << step << ',' << j << ',' << p.Y(j) << ',' << a << ',' << r.rho
             << ',' << r.my << '\n';
      total.rho += a * r.rho;
      total.mx += a * r.mx;
      total.normal = std::max(total.normal, r.normal);
      total.span = std::max(total.span, r.span);
      if (step <= 1 || step == steps || step % std::max(1, steps / 10) == 0)
        profiles << step << ',' << j << ',' << p.Y(j) << ',' << a << ','
                 << ux(j) << '\n';
    }
    out << step << ',' << drag[0] / norm << ',' << drag[1] / norm << ','
        << pressure[0] / norm << ',' << pressure[1] / norm << ','
        << check.max_ma << ',' << check.min_f << ',' << check.min_rho << ','
        << total.rho << ',' << total.mx << ',' << total.normal << ','
        << total.span << ',' << ux(8) << ',' << ux(15) << ',' << ux(7) << ','
        << ux(16) << ',' << force << '\n';
    if (second)
      outer << step << ',' << ux(6) << ',' << ux(17) << '\n';
    if (kinetic) {
      // Independent, pre-collision xy stress in two regular fluid layers.
      // Positive sign denotes positive drag on either face of the plate.
      auto* traction = stress.data();
      amrex::ParallelFor(4, [=] AMREX_GPU_DEVICE(int a) noexcept {
        constexpr auto x = d3q19::cx, y = d3q19::cy;
        int const j = a % 2 ? 16 + a / 2 : 7 - a / 2;
        double total_xy = 0;
        for (int k = 0; k < width; ++k)
          for (int i = 0; i < width; ++i) {
            double f[d3q19::ndir];
            reader.ReadCell(fields[0], i, j, k, f);
            auto const m = reader.ReadMoments(fields[0], 0, i, j, k);
            double xy = 0;
            for (int q = 1; q < d3q19::ndir; ++q)
              xy += f[q] * x[q] * y[q];
            // Half the second moment of Guo forcing, x impulse only.
            total_xy += xy - m.rho * m.ux * m.uy + .5 * m.uy * force;
          }
        traction[a] = (a % 2 ? -factor : factor) * total_xy / columns;
      });
      std::array<double, 4> host_stress{};
      amrex::Gpu::copy(amrex::Gpu::deviceToHost, stress.begin(), stress.end(),
                       host_stress.begin());
      stresses << step;
      for (double v : host_stress)
        stresses << ',' << v;
      stresses << '\n';
    }
    if (!check.Valid() || check.max_ma >= .3)
      out.flush();
    AMREX_ALWAYS_ASSERT(check.Valid() && check.max_ma < .3);
  }
  test::reflected_load_probe = nullptr;
  test::return_probe = nullptr;
  if (kinetic)
    stresses.close();
  if (second)
    outer.close();
  out.close();
  profiles.close();
  if (mode == 5)
    wave.close();
  if (incident_plan)
    lbm3d::ibm::detail::IncidentAccess::Check(*incident_plan, steps);
  AMREX_ALWAYS_ASSERT(out && profiles);
}
} // namespace
int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    Run();
  }
  amrex::Finalize();
}
