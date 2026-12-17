#include "SampleReference.H"
namespace {
// Exercise the same case mapper, sparse EB mask and callbacks as lbm3d.
void RunPackage(std::string const& directory, std::string const& path,
                int steps) {
  auto package = ReadCasePackage(directory);
  auto request = ReadRequest(path, false);
  SolverParameters parameters(.01);
  parameters.max_step = steps;
  auto run = LevelCount(package) == 1 ? RunSinglePackage : RunRefinedPackage;
  auto result =
      run(directory, package, MappingOptions{}, parameters, false, &request);
  AMREX_ALWAYS_ASSERT(result.step == steps);
}

void Run(std::string const& directory, std::string const& input, int steps,
         bool enabled, bool reverse) {
  auto package = ReadCasePackage(directory);
  auto const levels = LevelCount(package);
  std::vector<CaseDefinition> definitions(levels);
  std::vector<amrex::Geometry> geometries;
  std::vector<GridLayout> layouts;
  std::vector<amrex::DistributionMapping> mappings;
  for (int l = 0; l < levels; ++l) {
    auto const& boxes = LevelBoxes(package, l);
    geometries.push_back(LevelGeometry(package, l));
    amrex::Vector<int> owners(boxes.size());
    for (int i = 0; i < boxes.size(); ++i)
      owners[i] = (reverse ? boxes.size() - 1 - i : i) % mpi::NProcs();
    mappings.emplace_back(owners);
    layouts.push_back({boxes, mappings.back()});
    auto& definition = definitions[l];
    definition.boundary = package.boundary;
    definition.uniform_body_force = package.uniform_body_force;
    definition.initial_condition = [](InitialStateWriter& writer) {
      double const dx = writer.Geom().CellSize(0) / 32.;
      writer.Fill([=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        return Exact((i + .5) * dx, (j + .5) * dx, (k + .5) * dx);
      });
    };
  }
  std::unique_ptr<fwh::Sampling> plan;
  if (enabled) {
    auto request = ReadRequest(input, true);
    plan = std::make_unique<fwh::Sampling>(directory, package, mappings,
                                           OutputMask{}, request);
    for (int l = 0; l < levels; ++l) {
      auto const stats = plan->Stats(l);
      amrex::AllPrint() << "RANK " << mpi::MyProc() << " " << l << " "
                        << stats.rows << " " << stats.links << " "
                        << stats.sources << " " << stats.send << " "
                        << stats.receive << " " << stats.local_rows << " "
                        << stats.device_bytes << " " << stats.pinned_bytes
                        << "\n";
    }
  }
  SolverParameters parameters(.01);
  parameters.max_step = steps;
  auto event = [&](int l, LBM3D const& solver) {
    if (plan) {
      amrex::Print() << "EVENT " << l << " " << solver.Step() << "\n";
      plan->Complete(l, solver);
    }
  };
  auto finish = [](int level, LBM3D const& solver) {
    auto hash = State(solver);
    amrex::Print() << "STATE " << level << " " << solver.Step() << " " << hash
                   << "\n";
  };
  if (levels == 1) {
    Driver driver(parameters, std::move(definitions.front()),
                  geometries.front(), std::move(layouts.front()));
    driver.Run([&](auto const& solver) { event(0, solver); }, nullptr,
               [&](auto const& solver) {
                 if (plan)
                   plan->Initialize(std::vector<LBM3D const*>{&solver}, false);
               });
    finish(0, driver.Solver());
  } else {
    FixedHierarchyDriver driver(parameters, std::move(definitions),
                                std::move(geometries), std::move(layouts));
    std::vector<LBM3D const*> all;
    for (int l = 0; l < levels; ++l)
      all.push_back(&driver.Level(l));
    FixedHierarchyDriver::ChildObserver child;
    if (plan)
      child = event;
    driver.Run([&](auto const& hierarchy) { event(0, hierarchy.Level(0)); },
               nullptr,
               [&](auto const&) {
                 if (plan)
                   plan->Initialize(all, false);
               },
               child);
    for (int l = 0; l < levels; ++l)
      finish(l, driver.Level(l));
  }
}
} // namespace
int main(int argc, char** argv) {
  if (argc != 6)
    return 2;
  std::string directory = argv[1], input_file = argv[2];
  int const steps = std::stoi(argv[3]);
  std::string const mode = argv[4];
  bool const reverse = std::stoi(argv[5]);
  int count = 1;
  amrex::Initialize(count, argv, std::function<void()>{[]() {
                      amrex::ParmParse("amrex").add("the_arena_init_size", 0);
                    }});
  try {
    if (mode == "package")
      RunPackage(directory, input_file, steps);
    else
      Run(directory, input_file, steps, std::stoi(mode), reverse);
  } catch (std::exception const& error) {
    amrex::Abort(error.what());
  }
  amrex::Finalize();
}
