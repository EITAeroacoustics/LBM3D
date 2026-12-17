#include "Checkpoint.H"
#include "FwhOutput.H"
#include "FwhPlan.H"
#include "InterfaceBench.H"
#include "RunDiagnostics.H"
#include "RunRefinedPackage.H"
#include "SampleReference.H"
#include <FwhStencil.H>
#include <cmath>
#include <set>
#include <sys/resource.h>

namespace {
// The sweep injects two quadratures through the ordinary AA initial state.
// No propagation is involved. The dimensionless domain is [0,32]^3.
void Sweep(std::string const& directory) {
  auto package = ReadCasePackage(directory);
  AMREX_ALWAYS_ASSERT(mpi::NProcs() == 1 && LevelCount(package) == 1);
  auto geom = LevelGeometry(package, 0);
  fwh::LevelPlan plan;
  plan.boxes = LevelBoxes(package, 0);
  plan.mapping = CaseMapper({}).SelectLevel(directory, package, 0);
  auto& group = plan.groups.emplace_back();
  group.name = "sweep";
  group.level = 0;
  group.clock = {0, 0, 1};
  std::ofstream order("order.txt");
  for (auto const& face : package.fwh) {
    auto& surface = group.surfaces.emplace_back();
    surface.name = face.name;
    surface.points =
        case_io::ReadFwhPoints(directory, package, face, {plan.mapping});
    for (auto const& point : surface.points)
      order << face.name << " " << point.id << "\n";
  }
  order.close();
  plan.Build(package, OutputMask{});
  std::ofstream samples("quadrature.bin", std::ios::binary);
  std::vector<fwh::Macro> host(plan.stats.rows);
  SolverParameters parameters(.01);
  parameters.max_step = 0;
  for (int kind = 0; kind < 3; ++kind)
    for (int wavelength = 6; wavelength <= 64; ++wavelength) {
      double wave = 2 * std::acos(-1.) / wavelength;
      CaseDefinition definition;
      definition.boundary = package.boundary;
      definition.initial_condition = [=](InitialStateWriter& writer) {
        writer.Fill([=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
          double x = i + .5, y = j + .5, z = k + .5;
          double radius = ::sqrt((x - 16) * (x - 16) + (y - 16) * (y - 16) +
                                 (z - 16) * (z - 16));
          double r = kind == 0   ? x
                     : kind == 1 ? (x + 2 * y + 2 * z) / 3
                                 : radius;
          double a = kind == 2 ? .005 / radius : .005;
          return Moments{1 + a * ::cos(wave * r), a * ::sin(wave * r),
                         .0001 * (x - 2 * y + z), .001};
        });
      };
      Driver driver(parameters, std::move(definition), geom,
                    {plan.boxes, plan.mapping});
      driver.Run();
      plan.Sample(driver.Solver(),
                  [&](auto const&, auto const&, auto values, std::size_t n) {
                    AMREX_ALWAYS_ASSERT(n == host.size());
                    amrex::Gpu::copy(amrex::Gpu::deviceToHost, values,
                                     values + n, host.begin());
                    samples.write(reinterpret_cast<char const*>(host.data()),
                                  n * sizeof(fwh::Macro));
                  });
    }
  samples.close();
  AMREX_ALWAYS_ASSERT(samples.good() && order.good());
}

// The independent reference includes the physical AA reader and a CPU
// trilinear sum. Its Fourier projection separates propagation from sampling.
void Project(LBM3D const& solver) {
  auto field = Reference(solver);
  auto box = solver.DomainGeometry().Domain();
  double real = 0, imag = 0;
  for (amrex::BoxIterator cell(box); cell.ok(); ++cell) {
    auto m = field[box.index(cell())];
    double phase = 2 * std::acos(-1.) * (cell()[0] + .5) / 16;
    real += (m.rho - 1) * std::cos(phase);
    imag -= (m.rho - 1) * std::sin(phase);
  }
  amrex::Print() << std::setprecision(17) << "MODE " << solver.Step() << " "
                 << 2 * real / field.size() << " " << 2 * imag / field.size()
                 << "\n";
}
double Fence() {
  amrex::Gpu::streamSynchronize();
  mpi::Barrier();
  return amrex::second();
}
void Trial(std::string const& directory, LoadedCasePackage const& package,
           std::string const& groups, int steps, std::string mode, int trial) {
  bool const bench = trial >= 0, reference = mode == "reference",
             restart = mode == "resume";
  bool const writing = mode == "write" || mode == "wave" || restart;
  auto request = ReadRequest(groups, false);
  SolverParameters parameters(.01);
  parameters.max_step = steps;
  int levels = LevelCount(package);
  CaseMapper mapper({});
  std::vector<CaseDefinition> definitions(levels);
  std::vector<GridLayout> layouts;
  std::vector<amrex::Geometry> geometries;
  std::vector<amrex::DistributionMapping> mappings;
  for (int l = 0; l < levels; ++l) {
    mappings.push_back(mapper.SelectLevel(directory, package, l));
    layouts.push_back({LevelBoxes(package, l), mappings.back()});
    geometries.push_back(LevelGeometry(package, l));
    definitions[l].boundary = package.boundary;
    definitions[l].initial_condition = [](InitialStateWriter& writer) {
      double dx = writer.Geom().CellSize(0);
      writer.Fill([=] AMREX_GPU_DEVICE(int i, int, int) noexcept {
        double wave = .0001 * ::cos(0.39269908169872415481 * (i + .5) * dx);
        return Moments{1 + wave, wave / ::sqrt(3.), 0, 0};
      });
    };
  }
  RunDiagnostics diagnostics(geometries.back());
  Checkpoint checkpoint(directory, package, parameters, false);
  for (int l = 0; l < levels; ++l)
    checkpoint.Configure(definitions[l], l);
  std::unique_ptr<fwh::Output> output;
  std::unique_ptr<fwh::Sampling> plan;
  auto setup = Fence();
  if (writing) {
    input::FwhOutput options;
    options.directory = bench ? "batch" + std::to_string(trial) : mode;
    options.groups = request.groups;
    options.density = 1.;
    if (!bench)
      for (auto& control : options.groups)
        control.frames_per_file = 3;
    if (restart)
      options.restart_mode = "continue";
    output = std::make_unique<fwh::Output>(options, package, parameters, false);
    request = output->SamplingRequest();
    request.bind_checkpoint(checkpoint);
  } else if (bench) {
    request.retain_points = false;
    request.receive = [](auto const&, auto const&, auto*, std::size_t) {};
  }
  if (bench && writing && trial == 0) {
    auto publish = request.ready;
    request.ready = [publish](auto const& groups) {
      for (auto const* group : groups)
        for (auto const& face : group->surfaces)
          amrex::AllPrint() << "SPAN " << mpi::MyProc() << " " << face.name
                            << " " << face.points.size() << "\n";
      publish(groups);
    };
  }
  if (mode != "off")
    plan = std::make_unique<fwh::Sampling>(directory, package, mappings,
                                           OutputMask{}, request);
  double build = Fence() - setup;
  if (plan && bench) {
    auto stats = plan->Stats(0);
    AMREX_ALWAYS_ASSERT(
        stats.released_bytes >=
        stats.rows * static_cast<amrex::Long>(sizeof(case_io::FwhPoint)));
    amrex::AllPrint() << "ROUTE " << trial << " " << mode << " "
                      << mpi::MyProc() << " " << stats.send_peers << " "
                      << stats.receive_peers << " " << stats.released_bytes
                      << " " << stats.local_rows << "\n";
    amrex::Long cells = 0;
    for (int i = 0; i < layouts.front().boxes.size(); ++i)
      if (mappings.front()[i] == mpi::MyProc())
        cells += layouts.front().boxes[i].numPts();
    amrex::AllPrint() << "LOAD " << trial << " " << mode << " " << mpi::MyProc()
                      << " " << stats.rows << " " << stats.sources << " "
                      << stats.links << " " << stats.send << " "
                      << stats.receive << " " << stats.device_bytes << " "
                      << stats.pinned_bytes << " " << cells << "\n";
  }
  std::vector<LBM3D const*> all;
  double start = 0;
  auto init = [&](auto const&) {
    if (plan)
      plan->Initialize(all, checkpoint.Restarting());
    if (reference && levels == 1)
      Project(*all[0]);
    start = Fence();
  };
  auto advance = [&](auto const&) {
    if (plan)
      plan->Complete(0, *all[0]);
    if (reference && levels == 1)
      Project(*all[0]);
    if (bench && all[0]->Step() == 10)
      start = Fence();
    if (checkpoint.Periodic())
      checkpoint.Save(all, diagnostics);
  };
  auto finish = [&]() {
    if (output)
      output->Finish(steps);
    double seconds = Fence() - start;
    if (plan)
      plan->Report();
    if (!bench)
      for (int l = 0; l < levels; ++l) {
        auto hash = State(*all[l]);
        amrex::Print() << "FINAL " << l << " " << hash << "\n";
      }
    struct rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    amrex::Long rss = usage.ru_maxrss;
    mpi::ReduceLongMax(rss);
    amrex::Print() << std::setprecision(12) << "TRIAL " << trial << " " << mode
                   << " " << build << " " << seconds << " " << rss << "\n";
  };
  if (levels == 1) {
    Driver driver(parameters, std::move(definitions.front()),
                  geometries.front(), std::move(layouts.front()));
    all.push_back(&driver.Solver());
    driver.Run(advance, nullptr, init);
    finish();
  } else {
    FixedHierarchyDriver driver(parameters, std::move(definitions),
                                std::move(geometries), std::move(layouts));
    for (int l = 0; l < levels; ++l)
      all.push_back(&driver.Level(l));
    driver.Run(advance, nullptr, init, [&](int l, LBM3D const& solver) {
      if (plan)
        plan->Complete(l, solver);
    });
    finish();
  }
}
// Single-rank verification only. Read each nonzero support cell once per
// physical step, independent of the production interpolation and HDF5 path.
// The temporary sparse trace allows a second reconstruction on the CPU.
class SupportTrace {
  using Source = fwh::LevelPlan::Source;
  amrex::Gpu::DeviceVector<Source> m_sources;
  amrex::Gpu::DeviceVector<fwh::Macro> m_values;
  std::vector<fwh::Macro> m_host;
  std::ofstream m_file;

public:
  void Build(fwh::Group const& group, LBM3D const& wave, int level = 0) {
    std::set<std::array<int, 3>> cells;
    for (auto const& surface : group.surfaces)
      for (auto const& point : surface.points) {
        auto const& stencil = point.stencil;
        for (int j = 0; j < stencil.count; ++j) {
          if (stencil.sources[j].level != level)
            continue;
          auto cell = stencil.sources[j].cell;
          cells.insert({cell[0], cell[1], cell[2]});
        }
      }
    auto const& state = wave.DistributionState();
    std::vector<Source> sources;
    if (cells.empty())
      return;
    std::string prefix = level ? "fine_support" : "support";
    m_file.open(prefix + ".bin", std::ios::binary);
    std::ofstream index(prefix + ".txt");
    for (auto const& key : cells) {
      auto cell = amrex::IntVect(key);
      auto blocks = state.boxArray().intersections(amrex::Box(cell, cell));
      AMREX_ALWAYS_ASSERT(blocks.size() == 1);
      sources.push_back(
          {state.localindex(blocks.front().first), key[0], key[1], key[2]});
      index << key[0] << " " << key[1] << " " << key[2] << "\n";
    }
    index.close();
    AMREX_ALWAYS_ASSERT(index.good() && !sources.empty());
    m_sources.resize(sources.size());
    m_values.resize(sources.size());
    m_host.resize(sources.size());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, sources.begin(), sources.end(),
                     m_sources.begin());
  }
  void Record(LBM3D const& wave) {
    if (m_host.empty())
      return;
    auto reader = wave.MakePhysicalPopulationReader();
    auto fields = wave.DistributionState().const_arrays();
    auto sources = m_sources.data();
    auto values = m_values.data();
    amrex::ParallelFor(
        int(m_host.size()), [=] AMREX_GPU_DEVICE(int j) noexcept {
          auto s = sources[j];
          auto m = reader.ReadMoments(fields[s.local], s.local, s.i, s.j, s.k);
          values[j] = {m.rho, m.ux, m.uy, m.uz};
        });
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, m_values.begin(), m_values.end(),
                     m_host.begin());
    static_assert(sizeof(fwh::Macro) == 4 * sizeof(double));
    m_file.write(reinterpret_cast<char const*>(m_host.data()),
                 m_host.size() * sizeof(fwh::Macro));
  }
  void Close() {
    if (m_host.empty())
      return;
    m_file.close();
    AMREX_ALWAYS_ASSERT(m_file.good());
  }
};

// ProbeSeries only records synchronized coarse steps. For the independent
// fine-clock oracle read the physical AA cells at every substep, ignoring
// the sampled buffer and using no interpolation weights.
void FineTrace(std::string const& directory, std::string const& groups,
               int steps) {
  auto package = ReadCasePackage(directory);
  auto request = ReadRequest(groups, false);
  AMREX_ALWAYS_ASSERT(mpi::NProcs() == 1 && LevelCount(package) == 2 &&
                      request.groups.size() == 1);
  SupportTrace trace;
  int next = 0;
  request.receive = [&](auto const& group, LBM3D const& solver, auto const*,
                        std::size_t) {
    AMREX_ALWAYS_ASSERT(group.level == 1 && group.rounds == 1 &&
                        solver.Step() == next);
    if (!next)
      trace.Build(group, solver, 1);
    trace.Record(solver);
    ++next;
  };
  SolverParameters parameters(.01);
  parameters.max_step = steps;
  RunRefinedPackage(directory, package, {}, parameters, false, &request);
  AMREX_ALWAYS_ASSERT(next == 2 * steps + 1);
  trace.Close();
}

// Two single-rank point histories at actual cell centers, independent
// of the panel interpolation and FW-H output machinery.
void RecordCells(LBM3D const& wave, int n, std::ofstream& trace) {
  auto const& state = wave.DistributionState();
  auto reader = wave.MakePhysicalPopulationReader();
  int mid = n / 2;
  for (auto cell : {amrex::IntVect(3 * n / 4, mid, mid),
                    amrex::IntVect(mid + n / 8, mid + n / 8, mid + n / 8)}) {
    for (amrex::MFIter it(state); it.isValid(); ++it) {
      if (!it.validbox().contains(cell))
        continue;
      auto field = state.const_array(it);
      auto local = it.LocalIndex();
      amrex::Gpu::DeviceVector<Moments> point(1);
      auto* raw = point.data();
      amrex::ParallelFor(amrex::Box(cell, cell),
                         [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                           *raw = reader.ReadMoments(field, local, i, j, k);
                         });
      Moments m{};
      amrex::Gpu::copy(amrex::Gpu::deviceToHost, raw, raw + 1, &m);
      trace << wave.Time() << " " << m.rho << " " << m.ux << " " << m.uy << " "
            << m.uz << "\n";
    }
  }
}
// One compact pressure perturbation, followed by unforced AA evolution.
// The exterior is quiescent before release. Supply that history to the
// retarded-time solver without rewriting any published HDF5 samples.
void Pulse(std::string const& directory, std::string const& groups_path, int n,
           double stream) {
  auto package = ReadCasePackage(directory);
  auto geom = LevelGeometry(package, 0);
  AMREX_ALWAYS_ASSERT(mpi::NProcs() == 1 && LevelCount(package) <= 2 &&
                      n >= 48 && geom.Domain().length(0) == n &&
                      geom.CellSize(0) == 16. / n);
  auto mapping = CaseMapper({}).SelectLevel(directory, package, 0);
  auto boxes = LevelBoxes(package, 0);
  constexpr double nu = 0.0001;
  SolverParameters parameters(nu);
  parameters.max_step = 2 * n - 1;
  input::FwhOutput options;
  options.directory = "pulse";
  options.groups = ReadRequest(groups_path, false).groups;
  options.density = 1.;
  options.velocity = {stream, 0., 0.};
  for (auto& control : options.groups)
    control.frames_per_file = 64;
  fwh::Output output(options, package, parameters, false);
  auto request = output.SamplingRequest();
  CaseDefinition state, uniform;
  state.boundary = uniform.boundary = package.boundary;
  state.initial_condition = [stream](InitialStateWriter& writer) {
    double dx = writer.Geom().CellSize(0);
    writer.Fill([=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      double x = (i + .5) * dx - 8., y = (j + .5) * dx - 8.,
             z = (k + .5) * dx - 8.;
      double g = 1. - (x * x + y * y + z * z) / 6.25;
      double pressure = g > 0 ? 1.e-5 * g * g * g * g * g * g : 0.;
      return Moments{1. + 3. * pressure, stream, 0., 0.};
    });
  };
  uniform.initial_condition = [stream](InitialStateWriter& writer) {
    writer.Fill([=] AMREX_GPU_DEVICE(int, int, int) noexcept {
      return Moments{1., stream, 0., 0.};
    });
  };
  // Only the physical wave is subcycled. The auxiliary uniform clock
  // supplies the common L0 timestamps including the quiet prefix.
  std::vector<amrex::DistributionMapping> mappings{mapping};
  std::unique_ptr<LBM3D> single;
  std::unique_ptr<FixedHierarchyDriver> hierarchy;
  if (LevelCount(package) == 2) {
    mappings.push_back(CaseMapper({}).SelectLevel(directory, package, 1));
    auto fine = LevelBoxes(package, 1);
    auto bounds = fine.minimalBox();
    AMREX_ALWAYS_ASSERT(fine.numPts() == bounds.numPts());
    std::ofstream layout("refined.txt");
    for (int d = 0; d < 3; ++d)
      layout << bounds.smallEnd(d) << " " << bounds.bigEnd(d) + 1 << "\n";
    layout.close();
    AMREX_ALWAYS_ASSERT(layout.good());
    auto physical = parameters;
    physical.max_step = n - 1;
    hierarchy = std::make_unique<FixedHierarchyDriver>(
        physical, std::vector<CaseDefinition>{state, state},
        std::vector<amrex::Geometry>{geom, LevelGeometry(package, 1)},
        std::vector<GridLayout>{{boxes, mapping}, {fine, mappings[1]}});
  } else {
    single = std::make_unique<LBM3D>(nu, std::move(state), geom,
                                     GridLayout{boxes, mapping});
    single->InitData();
  }
  auto const& wave = hierarchy ? hierarchy->Level(0) : *single;
  LBM3D clock(nu, std::move(uniform), geom, {boxes, mapping});
  clock.InitData();
  SupportTrace support, fine_support;
  auto publish = request.ready;
  request.ready = [&](auto const& groups) {
    AMREX_ALWAYS_ASSERT(groups.size() == 1);
    support.Build(*groups.front(), wave);
    if (hierarchy)
      fine_support.Build(*groups.front(), hierarchy->Level(1), 1);
    publish(groups);
  };
  auto write = request.receive;
  AMREX_ALWAYS_ASSERT(options.groups.size() == 1);
  request.receive = [&](auto const& group, auto const& solver, auto data,
                        std::size_t count) {
    // All eight interpolation nodes of every panel lie outside the initial
    // pulse. Repeat the quiet step-zero trace for exactly 16 time units.
    if (solver.Step() == 0) {
      AMREX_ALWAYS_ASSERT(n % group.clock.interval == 0);
      AMREX_ALWAYS_ASSERT(group.rounds == 1);
      for (int i = 0; i < n; ++i) {
        // Preserve the physical sample cadence through the quiet prehistory.
        if (i % group.clock.interval == 0)
          write(group, clock, data, count);
        clock.AdvanceOneStep();
      }
    }
    AMREX_ALWAYS_ASSERT(clock.Step() == solver.Step() + n);
    support.Record(solver);
    if (hierarchy)
      fine_support.Record(hierarchy->Level(1));
    write(group, clock, data, count);
  };
  std::unique_ptr<fwh::Sampling> plan;
  std::ofstream trace("cells.txt");
  trace << std::setprecision(17);
  auto init = [&]() {
    plan = std::make_unique<fwh::Sampling>(directory, package, mappings,
                                           OutputMask{}, request);
    std::vector<LBM3D const*> levels{&wave};
    if (hierarchy)
      levels.push_back(&hierarchy->Level(1));
    plan->Initialize(levels, false);
    RecordCells(wave, n, trace);
  };
  auto observe = [&]() {
    if (hierarchy)
      AMREX_ALWAYS_ASSERT(hierarchy->Level(1).Step() == 2 * wave.Step());
    clock.AdvanceOneStep();
    plan->Complete(0, wave);
    RecordCells(wave, n, trace);
  };
  if (hierarchy) {
    hierarchy->Run([&](auto const&) { observe(); }, nullptr,
                   [&](auto const&) { init(); });
  } else {
    init();
    for (int i = 1; i < n; ++i) {
      single->AdvanceOneStep();
      observe();
    }
  }
  AMREX_ALWAYS_ASSERT(wave.Step() == n - 1 && clock.Step() == 2 * n - 1);
  support.Close();
  fine_support.Close();
  trace.close();
  AMREX_ALWAYS_ASSERT(trace.good());
  output.Finish(*parameters.max_step);
}
// F6 stage-one spatial fields, now evaluated at successive acoustic phases.
// The outer solver supplies only the production step/time clock. Reinitialize
// the physical AA populations for each phase to exclude LBM dispersion.
void AcousticFixture(std::string const& directory,
                     std::string const& groups_path, int steps, bool harmonic) {
  auto package = ReadCasePackage(directory);
  auto geom = LevelGeometry(package, 0);
  AMREX_ALWAYS_ASSERT(LevelCount(package) == 1 && geom.CellSize(0) == 1 &&
                      geom.Domain().length(0) == 32 && steps > 0);
  auto mapping = CaseMapper({}).SelectLevel(directory, package, 0);
  auto boxes = LevelBoxes(package, 0);
  SolverParameters parameters(.01);
  parameters.max_step = steps;
  input::FwhOutput options;
  options.directory = harmonic ? "harmonic" : "analytic";
  options.groups = ReadRequest(groups_path, false).groups;
  options.density = 1.;
  for (auto& control : options.groups)
    control.frames_per_file = 23;
  fwh::Output output(options, package, parameters, false);
  auto request = output.SamplingRequest();
  // Bind the usual static geometry once. The manufactured states always
  // have step zero, so sample them on a separate zero-step level plan.
  fwh::LevelPlan spatial;
  spatial.mapping = mapping;
  spatial.boxes = boxes;
  auto publish = request.ready;
  request.ready = [&](auto const& groups) {
    AMREX_ALWAYS_ASSERT(groups.size() == 1 && groups[0]->clock.start == 0 &&
                        groups[0]->clock.interval == 1 &&
                        groups[0]->clock.end >= steps);
    publish(groups);
    spatial.groups.push_back(*groups.front());
    for (auto& face : spatial.groups.front().surfaces)
      face.mesh = {};
  };
  fwh::Sampling geometry(directory, package, {mapping}, OutputMask{}, request);
  spatial.Build(package, OutputMask{});
  CaseDefinition uniform;
  uniform.boundary = package.boundary;
  uniform.initial_condition = [](InitialStateWriter& writer) {
    writer.Fill([] AMREX_GPU_DEVICE(int, int, int) noexcept {
      return Moments{1., 0., 0., 0.};
    });
  };
  LBM3D clock(.01, std::move(uniform), geom, {boxes, mapping});
  clock.InitData();
  for (int step = 0; step <= steps; ++step) {
    if (step)
      clock.AdvanceOneStep();
    double time = clock.Time();
    CaseDefinition state;
    state.boundary = package.boundary;
    state.initial_condition = [time, harmonic](InitialStateWriter& writer) {
      writer.Fill([=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        // Outgoing monopole p'=A cos(k r-omega t)/r. The radial velocity
        // includes the near-field term from rho0 du/dt = -grad p'.
        double x = i + .5 - 16, y = j + .5 - 16, z = k + .5 - 16;
        double radius = ::sqrt(x * x + y * y + z * z);
        // 28 layer steps per period gives exact DFT bins.
        double wave_number = harmonic ? 6.2831853071795864769 * ::sqrt(3.) / 28.
                                      : 0.39269908169872415481;
        double sound = 1. / ::sqrt(3.);
        double phase = wave_number * (radius - sound * time);
        double amplitude = 1.e-5 / radius;
        double radial = amplitude / sound *
                        (::cos(phase) - ::sin(phase) / (wave_number * radius));
        return Moments{1. + 3. * amplitude * ::cos(phase), radial * x / radius,
                       radial * y / radius, radial * z / radius};
      });
    };
    LBM3D source(.01, std::move(state), geom, {boxes, mapping});
    source.InitData();
    spatial.Sample(source, [&](auto const& group, auto const&, auto data,
                               std::size_t count) {
      request.receive(group, clock, data, count);
    });
  }
  output.Finish(steps);
}
} // namespace
int main(int argc, char** argv) {
  if (argc != 6)
    return 2;
  std::string directory = argv[1], groups = argv[2], mode = argv[4];
  int steps = std::stoi(argv[3]), repeats = std::stoi(argv[5]), count = 1;
  amrex::Initialize(count, argv, std::function<void()>{[]() {
                      amrex::ParmParse("amrex").add("the_arena_init_size", 0);
                    }});
  try {
    AMREX_ALWAYS_ASSERT(mpi::NProcs() <= 2);
    if (mode == "fine_trace")
      FineTrace(directory, groups, steps);
    else if (mode == "interface_pulse")
      interface_bench::Pulse(directory, groups, steps);
    else if (mode == "interface")
      interface_bench::Run(directory, groups, steps, repeats);
    else if (mode == "pulse" || mode == "convected")
      Pulse(directory, groups, steps, mode == "convected" ? .04 : 0.);
    else if (mode == "analytic" || mode == "harmonic")
      AcousticFixture(directory, groups, steps, mode == "harmonic");
    else if (mode == "sweep")
      Sweep(directory);
    else {
      auto package = ReadCasePackage(directory);
      if (mode == "wave") {
        amrex::ParmParse pp("checkpoint");
        pp.add("prefix", std::string("state"));
        pp.add("interval", steps / 2);
        pp.add("hdf5_driver", std::string("mpio"));
      }
      if (mode == "resume")
        amrex::ParmParse("restart").add("path", std::string("state_") +
                                                    std::to_string(steps / 2));
      if (mode == "bench") {
        std::array<std::string, 3> modes{"off", "sample", "write"};
        for (int trial = 0; trial < repeats; ++trial)
          for (int i = 0; i < 3; ++i)
            Trial(directory, package, groups, steps, modes[(i + trial) % 3],
                  trial);
      } else
        Trial(directory, package, groups, steps, mode, -1);
    }
  } catch (std::exception const& error) {
    amrex::Abort(error.what());
  }
  amrex::Finalize();
}
