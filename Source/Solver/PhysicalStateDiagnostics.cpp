#include "CoveredCellPlan.H"
#include "PhysicalStateDiagnostics.H"
#include "PhysicalStateDiagnosticsPlan.H"

#include <LBM3D.H>
#include <PhysicalPopulationValidation.H>
#include <PhysicalPopulations.H>

#include <AMReX_Math.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <limits>
#include <vector>

namespace lbm3d {
namespace {

amrex::Long LocalInvalidCells(LBM3D const& solver,
                              CoveredCellPlan const* covered) {
  auto const& distribution = solver.DistributionState();
  auto const physical = solver.MakePhysicalPopulationReader();
  if (covered == nullptr) {
    return detail::CountInvalidPhysicalCells(distribution, physical,
                                             detail::NoCoveredCells{});
  }
  return detail::CountInvalidPhysicalCells(distribution, physical,
                                           covered->View());
}

template <typename IsCovered>
amrex::Long FirstInvalidSlot(LBM3D const& solver, IsCovered is_covered) {
  auto const& distribution = solver.DistributionState();
  auto const stored = distribution.const_arrays();
  auto const physical = solver.MakePhysicalPopulationReader();
  auto const& domain = solver.DomainGeometry().Domain();
  int const lo_x = domain.smallEnd(0);
  int const lo_y = domain.smallEnd(1);
  int const lo_z = domain.smallEnd(2);
  amrex::Long const nx = domain.length(0);
  amrex::Long const ny = domain.length(1);
  amrex::Long const missing = std::numeric_limits<amrex::Long>::max();
  amrex::Long first = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpMin>{}, amrex::TypeList<amrex::Long>{},
      distribution, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> amrex::GpuTuple<amrex::Long> {
        if (is_covered(box, i, j, k)) {
          return {missing};
        }
        amrex::Real values[d3q19::ndir];
        physical.ReadCell(stored[box], i, j, k, values);
        int bad_q = d3q19::ndir;
        for (int q = 0; q < d3q19::ndir; ++q) {
          if (!amrex::Math::isfinite(values[q]) || values[q] <= 0.0) {
            bad_q = q;
            break;
          }
        }
        if (bad_q == d3q19::ndir &&
            detail::ValidPhysicalCell(values, physical, box, i, j, k)) {
          return {missing};
        }
        amrex::Long const cell =
            (amrex::Long(k - lo_z) * ny + (j - lo_y)) * nx + (i - lo_x);
        return {cell * (d3q19::ndir + 1) + bad_q};
      });
  auto const type = amrex::ParallelDescriptor::Mpi_typemap<amrex::Long>::type();
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &first, 1, type, MPI_MIN,
                               amrex::ParallelContext::CommunicatorSub()));
  return first;
}

amrex::Long FirstInvalidSlot(LBM3D const& solver,
                             CoveredCellPlan const* covered) {
  if (covered == nullptr) {
    return FirstInvalidSlot(solver, detail::NoCoveredCells{});
  }
  return FirstInvalidSlot(solver, covered->View());
}

} // namespace

PhysicalStateCheck detail::CheckPhysicalStates(
    std::vector<LBM3D const*> const& levels,
    std::vector<CoveredCellPlan const*> const& covered_plans) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !levels.empty() && levels.size() == covered_plans.size(),
      "Physical state check requires one coverage plan per level.");
  std::vector<amrex::Long> invalid_cells(levels.size());
  for (std::size_t level = 0; level < levels.size(); ++level) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(levels[level] != nullptr,
                                     "Physical state check has a null level.");
    invalid_cells[level] =
        LocalInvalidCells(*levels[level], covered_plans[level]);
  }
  auto const type = amrex::ParallelDescriptor::Mpi_typemap<amrex::Long>::type();
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, invalid_cells.data(),
                               static_cast<int>(invalid_cells.size()), type,
                               MPI_SUM,
                               amrex::ParallelContext::CommunicatorSub()));
  for (std::size_t level = 0; level < levels.size(); ++level) {
    if (invalid_cells[level] == 0) {
      continue;
    }
    LBM3D const& solver = *levels[level];
    PhysicalStateCheck result;
    result.invalid_cells = invalid_cells[level];
    result.step = solver.Step();
    result.level = static_cast<int>(level);
    amrex::Long const first = FirstInvalidSlot(solver, covered_plans[level]);
    if (first != std::numeric_limits<amrex::Long>::max()) {
      auto const& domain = solver.DomainGeometry().Domain();
      amrex::Long const nx = domain.length(0);
      amrex::Long const ny = domain.length(1);
      amrex::Long const cell = first / (d3q19::ndir + 1);
      result.first_direction = static_cast<int>(first % (d3q19::ndir + 1));
      result.first_cell = {
          domain.smallEnd(0) + static_cast<int>(cell % nx),
          domain.smallEnd(1) + static_cast<int>((cell / nx) % ny),
          domain.smallEnd(2) + static_cast<int>(cell / (nx * ny))};
      result.first_located = true;
    }
    return result;
  }
  return PhysicalStateCheck{};
}

PhysicalStateCheck CheckPhysicalState(LBM3D const& solver) {
  PhysicalStateCheck result = detail::CheckPhysicalStates({&solver}, {nullptr});
  result.level = -1;
  return result;
}

PhysicalStateMetrics ReducePhysicalStateMetrics(LBM3D const& solver) {
  auto const& distribution = solver.DistributionState();
  auto const populations = distribution.const_arrays();
  auto const physical = solver.MakePhysicalPopulationReader();
  auto const reduced = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum,
                      amrex::ReduceOpMin, amrex::ReduceOpMin,
                      amrex::ReduceOpSum>{},
      amrex::TypeList<amrex::Real, amrex::Real, amrex::Real, amrex::Real,
                      unsigned long long>{},
      distribution, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
          -> amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Real, amrex::Real,
                             unsigned long long> {
        amrex::Real values[d3q19::ndir];
        physical.ReadCell(populations[box], i, j, k, values);
        unsigned long long bad = 0;
        amrex::Real min_f = std::numeric_limits<amrex::Real>::max();
        for (int q = 0; q < d3q19::ndir; ++q) {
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
        auto const moments = physical.MomentsFrom(values, box, i, j, k);
        amrex::Real const rho = moments.rho;
        amrex::Real const ux = moments.ux;
        amrex::Real const uy = moments.uy;
        amrex::Real const uz = moments.uz;
        bad = !(amrex::Math::isfinite(rho) && amrex::Math::isfinite(ux) &&
                amrex::Math::isfinite(uy) && amrex::Math::isfinite(uz));
        amrex::Real const mass =
            amrex::Math::isfinite(rho) ? rho : amrex::Real(0.0);
        amrex::Real const kinetic =
            bad == 0 ? amrex::Real(0.5) * rho * (ux * ux + uy * uy + uz * uz)
                     : amrex::Real(0.0);
        amrex::Real const min_rho =
            amrex::Math::isfinite(rho)
                ? rho
                : std::numeric_limits<amrex::Real>::max();
        return {mass, kinetic, min_rho, min_f, bad};
      });
  amrex::Real sums[2] = {amrex::get<0>(reduced), amrex::get<1>(reduced)};
  amrex::Real minimums[2] = {amrex::get<2>(reduced), amrex::get<3>(reduced)};
  unsigned long long nonfinite = amrex::get<4>(reduced);
  MPI_Comm const communicator = amrex::ParallelContext::CommunicatorSub();
  auto const real_type =
      amrex::ParallelDescriptor::Mpi_typemap<amrex::Real>::type();
  BL_MPI_REQUIRE(
      MPI_Allreduce(MPI_IN_PLACE, sums, 2, real_type, MPI_SUM, communicator));
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, minimums, 2, real_type, MPI_MIN,
                               communicator));
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &nonfinite, 1,
                               MPI_UNSIGNED_LONG_LONG, MPI_SUM, communicator));
  amrex::Long const valid_cells = distribution.boxArray().numPts();
  amrex::Real const cells = static_cast<amrex::Real>(valid_cells);
  return {valid_cells, sums[0] / cells, sums[1] / cells,
          nonfinite,   minimums[0],     minimums[1]};
}

} // namespace lbm3d
