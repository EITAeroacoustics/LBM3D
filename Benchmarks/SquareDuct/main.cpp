#include "SquareDuctCase.H"

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <Driver.H>
#include <SolverInput.H>

#include <cmath>
#include <iomanip>
#include <limits>
#include <vector>

namespace {

std::vector<amrex::Real> ReferenceProfile(int nx, int nz, amrex::Real lx,
                                          amrex::Real lz, amrex::Real nu,
                                          amrex::Real force_y,
                                          amrex::Real time) {
  constexpr int largest_odd_mode = 127;
  amrex::Real const pi = std::acos(amrex::Real(-1.0));
  std::vector<amrex::Real> profile(nx * nz, 0.0);
  for (int m = 1; m <= largest_odd_mode; m += 2) {
    for (int n = 1; n <= largest_odd_mode; n += 2) {
      amrex::Real const wave2 = m * m / (lx * lx) + n * n / (lz * lz);
      amrex::Real const coefficient =
          16.0 * force_y / (nu * pi * pi * pi * pi * m * n * wave2) *
          (1.0 - std::exp(-nu * pi * pi * wave2 * time));
      for (int k = 0; k < nz; ++k) {
        amrex::Real const z = (k + 0.5) / nz;
        amrex::Real const sz = std::sin(n * pi * z);
        for (int i = 0; i < nx; ++i) {
          amrex::Real const x = (i + 0.5) / nx;
          profile[k * nx + i] += coefficient * std::sin(m * pi * x) * sz;
        }
      }
    }
  }
  return profile;
}

void CompareWithReference(lbm3d::LBM3D const& solver, amrex::Real nu) {
  auto const& geom = solver.DomainGeometry();
  auto const& domain = geom.Domain();
  int const nx = domain.length(0);
  int const ny = domain.length(1);
  int const nz = domain.length(2);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      nx == nz, "Square duct requires equal x/z resolution.");
  amrex::Real force_y;
  amrex::ParmParse("duct").get("force_y", force_y);
  auto const lo = geom.ProbLoArray();
  auto const hi = geom.ProbHiArray();
  std::vector<amrex::Real> const reference = ReferenceProfile(
      nx, nz, hi[0] - lo[0], hi[2] - lo[2], nu, force_y, solver.Time());
  std::vector<amrex::Real> const steady_reference =
      ReferenceProfile(nx, nz, hi[0] - lo[0], hi[2] - lo[2], nu, force_y,
                       std::numeric_limits<amrex::Real>::infinity());
  amrex::Gpu::DeviceVector<amrex::Real> reference_device(reference.size());
  amrex::Gpu::DeviceVector<amrex::Real> steady_device(steady_reference.size());
  amrex::Gpu::copy(amrex::Gpu::hostToDevice, reference.begin(), reference.end(),
                   reference_device.begin());
  amrex::Gpu::copy(amrex::Gpu::hostToDevice, steady_reference.begin(),
                   steady_reference.end(), steady_device.begin());
  amrex::Gpu::streamSynchronize();

  auto const& distribution = solver.DistributionState();
  auto const arrays = distribution.const_arrays();
  auto const physical = solver.MakePhysicalPopulationReader();
  auto const* expected = reference_device.data();
  auto const* steady_expected = steady_device.data();
  auto const sums = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum,
                      amrex::ReduceOpSum, amrex::ReduceOpSum,
                      amrex::ReduceOpSum, amrex::ReduceOpSum,
                      amrex::ReduceOpSum>{},
      amrex::TypeList<amrex::Real, amrex::Real, amrex::Real, amrex::Real,
                      amrex::Real, amrex::Real, amrex::Real>{},
      distribution, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
          -> amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Real, amrex::Real,
                             amrex::Real, amrex::Real, amrex::Real> {
        auto const macro = physical.ReadMoments(arrays[box], i, j, k);
        amrex::Real const exact = expected[k * nx + i];
        amrex::Real const steady = steady_expected[k * nx + i];
        amrex::Real const delta = macro.uy - exact;
        amrex::Real const steady_delta = macro.uy - steady;
        return {delta * delta,
                exact * exact,
                steady_delta * steady_delta,
                steady * steady,
                macro.ux * macro.ux + macro.uz * macro.uz,
                macro.rho,
                macro.uy};
      });
  amrex::Real totals[7] = {amrex::get<0>(sums), amrex::get<1>(sums),
                           amrex::get<2>(sums), amrex::get<3>(sums),
                           amrex::get<4>(sums), amrex::get<5>(sums),
                           amrex::get<6>(sums)};
  amrex::ParallelDescriptor::ReduceRealSum(totals, 7);
  amrex::Real const cells = amrex::Real(nx) * ny * nz;
  amrex::Print() << std::setprecision(17) << "DUCT_METRICS nx=" << nx
                 << " ny=" << ny << " nz=" << nz << " step=" << solver.Step()
                 << " time=" << solver.Time()
                 << " relative_l2=" << std::sqrt(totals[0] / totals[1])
                 << " steady_relative_l2=" << std::sqrt(totals[2] / totals[3])
                 << " transverse_rms=" << std::sqrt(totals[4] / cells)
                 << " mean_rho=" << totals[5] / cells
                 << " mean_uy=" << totals[6] / cells << '\n';
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    auto const parameters = lbm3d::ReadSolverParameters();
    lbm3d::Driver driver(parameters, square_duct::MakeCaseDefinition());
    driver.Run();
    CompareWithReference(driver.Solver(), parameters.nu);
  }
  amrex::Finalize();
}
