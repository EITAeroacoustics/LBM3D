#include "StateMetrics.H"
#include "CoveredCellPlan.H"

#include <LBM3D.H>
#include <PhysicalPopulationValidation.H>
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_Math.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <mpi.h>

#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace lbm3d {

namespace {

template <typename IsCovered>
amrex::Long CountInvalidCells(DistributionFab const& distribution,
                              PhysicalPopulationReader physical,
                              IsCovered is_covered) {
  auto const stored = distribution.const_arrays();
  return amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum>{}, amrex::TypeList<amrex::Long>{},
      distribution, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> amrex::GpuTuple<amrex::Long> {
        if (is_covered(box, i, j, k)) {
          return {amrex::Long(0)};
        }
        amrex::Real populations[d3q19::ndir];
        physical.ReadCell(stored[box], i, j, k, populations);
        return {detail::ValidPhysicalCell(populations, physical)
                    ? amrex::Long(0)
                    : amrex::Long(1)};
      });
}

amrex::Long LocalInvalidCells(LBM3D const& solver,
                              CoveredCellPlan const* covered) {
  auto const& distribution = solver.DistributionState();
  auto const physical = solver.MakePhysicalPopulationReader();
  if (covered == nullptr) {
    return CountInvalidCells(
        distribution, physical,
        [] AMREX_GPU_DEVICE(int, int, int, int) noexcept { return false; });
  }
  return CountInvalidCells(distribution, physical, covered->View());
}

void RequireValidState(amrex::Long invalid_cells, int step, int level = -1) {
  if (invalid_cells == 0) {
    return;
  }
  std::string const level_detail =
      level >= 0 ? " level=" + std::to_string(level) : "";
  amrex::Abort("Final LBM state has nonfinite or nonpositive populations, "
               "or invalid density/velocity. step=" +
               std::to_string(step) + level_detail +
               " invalid_cells=" + std::to_string(invalid_cells) +
               "; inspect the last step and its boundary or correction "
               "inputs.");
}

void ValidateState(LBM3D const& solver, CoveredCellPlan const* covered) {
  amrex::Long invalid_cells = LocalInvalidCells(solver, covered);
  amrex::ParallelDescriptor::ReduceLongSum(invalid_cells);
  RequireValidState(invalid_cells, solver.Step());
}

} // namespace

void ValidateFinalState(LBM3D const& solver) { ValidateState(solver, nullptr); }

void ValidateCompositeState(
    std::vector<LBM3D const*> const& levels,
    std::vector<CoveredCellPlan const*> const& covered_plans) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      levels.size() >= 2 && levels.size() == covered_plans.size(),
      "Composite state validation requires one coverage plan per level.");
  std::vector<amrex::Long> invalid_cells(levels.size());
  for (std::size_t level = 0; level < levels.size(); ++level) {
    invalid_cells[level] =
        LocalInvalidCells(*levels[level], covered_plans[level]);
  }
  auto const type = amrex::ParallelDescriptor::Mpi_typemap<amrex::Long>::type();
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, invalid_cells.data(),
                               static_cast<int>(invalid_cells.size()), type,
                               MPI_SUM,
                               amrex::ParallelContext::CommunicatorSub()));
  for (std::size_t level = 0; level < levels.size(); ++level) {
    RequireValidState(invalid_cells[level], levels[level]->Step(),
                      static_cast<int>(level));
  }
}

void PrintStateMetrics(LBM3D const& solver) {
  auto const& f = solver.DistributionState();
  auto const populations = f.const_arrays();
  auto const physical = solver.MakePhysicalPopulationReader();
  auto const reduced = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum,
                      amrex::ReduceOpMin, amrex::ReduceOpMin,
                      amrex::ReduceOpSum>{},
      amrex::TypeList<amrex::Real, amrex::Real, amrex::Real, amrex::Real,
                      unsigned long long>{},
      f, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
          -> amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Real, amrex::Real,
                             unsigned long long> {
        amrex::Real values[lbm3d::d3q19::ndir];
        physical.ReadCell(populations[box], i, j, k, values);
        unsigned long long bad = 0;
        amrex::Real min_f = std::numeric_limits<amrex::Real>::max();
        for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
          amrex::Real const fq = values[q];
          if (amrex::Math::isfinite(fq)) {
            min_f = amrex::min(min_f, fq);
          } else {
            ++bad;
          }
        }
        if (bad != 0 || min_f <= amrex::Real(0.0)) {
          return {amrex::Real(0.0), amrex::Real(0.0),
                  std::numeric_limits<amrex::Real>::max(), min_f, bad};
        }
        auto const moments = physical.MomentsFrom(values);
        amrex::Real const r = moments.rho;
        amrex::Real const ux = moments.ux;
        amrex::Real const uy = moments.uy;
        amrex::Real const uz = moments.uz;
        bad = !(amrex::Math::isfinite(r) && amrex::Math::isfinite(ux) &&
                amrex::Math::isfinite(uy) && amrex::Math::isfinite(uz));
        amrex::Real const mass =
            amrex::Math::isfinite(r) ? r : amrex::Real(0.0);
        amrex::Real const kinetic =
            bad == 0 ? amrex::Real(0.5) * r * (ux * ux + uy * uy + uz * uz)
                     : amrex::Real(0.0);
        amrex::Real const min_rho =
            amrex::Math::isfinite(r) ? r
                                     : std::numeric_limits<amrex::Real>::max();
        return {mass, kinetic, min_rho, min_f, bad};
      });
  amrex::Real sums[2] = {amrex::get<0>(reduced), amrex::get<1>(reduced)};
  amrex::Real minimums[2] = {amrex::get<2>(reduced), amrex::get<3>(reduced)};
  unsigned long long nonfinite = amrex::get<4>(reduced);
  MPI_Comm const comm = amrex::ParallelContext::CommunicatorSub();
  auto const real_type =
      amrex::ParallelDescriptor::Mpi_typemap<amrex::Real>::type();
  BL_MPI_REQUIRE(
      MPI_Allreduce(MPI_IN_PLACE, sums, 2, real_type, MPI_SUM, comm));
  BL_MPI_REQUIRE(
      MPI_Allreduce(MPI_IN_PLACE, minimums, 2, real_type, MPI_MIN, comm));
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &nonfinite, 1,
                               MPI_UNSIGNED_LONG_LONG, MPI_SUM, comm));
  if (nonfinite != 0 || minimums[0] <= amrex::Real(0.0) ||
      minimums[1] <= amrex::Real(0.0)) {
    std::ostringstream message;
    message << std::setprecision(17)
            << "LBM state has a nonfinite or nonpositive density or "
               "population. step="
            << solver.Step() << " nonfinite=" << nonfinite
            << " min_rho=" << minimums[0] << " min_f=" << minimums[1]
            << "; inspect collision, boundary and correction inputs.";
    amrex::Abort(message.str());
  }
  amrex::Long const valid_cells = f.boxArray().numPts();
  amrex::Real const cells = static_cast<amrex::Real>(valid_cells);
  amrex::Print() << std::setprecision(17)
                 << "LBM_METRICS step=" << solver.Step()
                 << " time=" << solver.Time() << " cells=" << valid_cells
                 << " mean_rho=" << sums[0] / cells
                 << " mean_kinetic=" << sums[1] / cells
                 << " nonfinite=" << nonfinite << " min_rho=" << minimums[0]
                 << " min_f=" << minimums[1] << '\n';
}

} // namespace lbm3d
