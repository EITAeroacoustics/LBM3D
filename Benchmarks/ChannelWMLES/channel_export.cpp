// Offline V3.1 research checkpoint export. No pilot format is accepted
// by the production solver. Never advance or reconstruct a distribution.
#include "ChannelCheckpoint.H"
#include <CasePackage.H>
#include <Checkpoint.H>
#include <RunDiagnostics.H>
#include <SolverInput.H>
#include <AMReX_ParmParse.H>
#include <limits>

namespace {
void Export() {
  using namespace lbm3d;
  namespace fs = std::filesystem;
  amrex::ParmParse pp("channel");
  std::string directory, source, prefix;
  int layer = 0, interval = 0;
  pp.get("package", directory);
  pp.get("restart", source);
  pp.get("prefix", prefix);
  pp.get("layer", layer);
  pp.get("interval", interval);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!source.empty() && !directory.empty() &&
                                       !prefix.empty() && interval > 0 &&
                                       layer > 0,
                                   "Invalid channel export parameters");
  input::ProtectedInputs(directory, source)
      .Check(
          fs::absolute(prefix).parent_path(),
          "Choose an export directory outside the package and pilot archive");
  auto const package = ReadCasePackage(directory);
  constexpr double nu = 0.004 / 587.19, drive = 0.004 * 0.004;
  SolverInput options{
      SolverParameters(nu),
      ModelOptions::Parse("smagorinsky", 0.1, "spalding", layer)};
  options.Model().ValidatePackage(package);
  auto const geometry = LevelGeometry(package, 0);
  auto const domain = geometry.Domain();
  int const half = domain.length(1) / 2;
  auto const force = package.uniform_body_force;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      (half >= 4 && half <= 256 && domain.smallEnd() == amrex::IntVect(0) &&
       domain.length() == amrex::IntVect(6 * half, 2 * half, 3 * half) &&
       package.prob_lo == std::array<double, 3>{0., 0., 0.} &&
       package.prob_hi == std::array<double, 3>{6., 2., 3.} &&
       force.x == drive && force.y == 0. && force.z == 0. &&
       package.units == "dimensionless"),
      "Channel export requires the V3.1 geometry and fixed drive");
  // CHANNEL_AA1 identifies the shape but has no separate box table.
  // Recreate the original AMReX layout and require identical box IDs.
  amrex::BoxArray original(domain);
  original.maxSize(amrex::IntVect(64));
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      original == package.boxes,
      "Channel export requires the pilot box order and extents");
  auto const physics = MakePhysicsPlan(options.Model()).solver;
  auto const identity = channel::Identity(half, layer, false, true, true,
                                          interval, true, nu, drive, physics);
  CaseDefinition problem;
  problem.boundary = package.boundary;
  problem.uniform_body_force = force;
  channel::Resume(problem, source, identity, interval,
                  std::numeric_limits<int>::max());
  LBM3D solver(nu, physics, std::move(problem), geometry,
               {original, amrex::DistributionMapping(original)});
  solver.InitData();
  options.parameters.max_step = solver.Step();
  DiagnosticsConfig config(geometry);
  PreparedDiagnostics prepared;
  RunDiagnostics diagnostics(config, prepared);
  CheckpointConfig output;
  output.prefix = prefix;
  output.driver = "mpio";
  CheckpointPlan plan(directory, package, options, output, config);
  CheckpointWriter writer(plan);
  AMREX_ALWAYS_ASSERT(writer.Save({&solver}, diagnostics, true));
  amrex::Print() << "CHANNEL_EXPORT step=" << solver.Step() << " half=" << half
                 << " layer=" << layer << "\n";
}
} // namespace

int main(int argc, char** argv) {
  amrex::Initialize(argc, argv);
  try {
    Export();
  } catch (std::exception const& e) {
    amrex::Abort(e.what());
  }
  amrex::Finalize();
}
