#include "StateMetrics.H"
#include "CoverageMask.H"

#include <LBM3D.H>
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_Math.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <iomanip>
#include <limits>

namespace lbm3d {

namespace {

template <typename IsCovered>
amrex::Long CountInvalidCells(DistributionFab const& distribution,
                              PhysicalPopulationReader physical,
                              bool require_positive_populations,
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
        bool valid = true;
        for (int q = 0; q < d3q19::ndir; ++q) {
          valid = valid && amrex::Math::isfinite(populations[q]) &&
                  (!require_positive_populations || populations[q] > 0.0);
        }
        auto const moments = physical.MomentsFrom(populations);
        valid = valid && amrex::Math::isfinite(moments.rho) &&
                moments.rho > amrex::Real(0.0) &&
                amrex::Math::isfinite(moments.ux) &&
                amrex::Math::isfinite(moments.uy) &&
                amrex::Math::isfinite(moments.uz);
        return {valid ? amrex::Long(0) : amrex::Long(1)};
      });
}

void ValidateState(LBM3D const& solver, amrex::BoxArray const* excluded_regions,
                   bool require_positive_populations) {
  auto const& distribution = solver.DistributionState();
  auto const physical = solver.MakePhysicalPopulationReader();
  amrex::Long invalid_cells;
  if (excluded_regions == nullptr) {
    invalid_cells = CountInvalidCells(
        distribution, physical, require_positive_populations,
        [] AMREX_GPU_DEVICE(int, int, int, int) noexcept { return false; });
  } else {
    amrex::iMultiFab mask(distribution.boxArray(),
                          distribution.DistributionMap(), 1, 0);
    FillCoveredCellMask(mask, excluded_regions);
    auto const covered = mask.const_arrays();
    invalid_cells = CountInvalidCells(
        distribution, physical, require_positive_populations,
        [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept {
          return covered[box](i, j, k) != 0;
        });
  }
  amrex::ParallelDescriptor::ReduceLongSum(invalid_cells);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      invalid_cells == 0,
      require_positive_populations
          ? "Refined LBM state has nonfinite or nonpositive populations, or "
            "invalid density/velocity."
          : "Final LBM state has nonfinite populations or invalid "
            "density/velocity.");
}

} // namespace

void ValidateFinalState(LBM3D const& solver, amrex::Box const* excluded_region,
                        bool require_positive_populations) {
  if (excluded_region == nullptr) {
    ValidateState(solver, nullptr, require_positive_populations);
  } else {
    amrex::BoxArray const regions(*excluded_region);
    ValidateState(solver, &regions, require_positive_populations);
  }
}

void ValidateFinalState(LBM3D const& solver,
                        amrex::BoxArray const& excluded_regions,
                        bool require_positive_populations) {
  ValidateState(solver, &excluded_regions, require_positive_populations);
}

void PrintStateMetrics(LBM3D const& solver) {
  auto const& f = solver.DistributionState();
  auto const& geom = solver.DomainGeometry();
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
        auto const moments = physical.MomentsFrom(values);
        amrex::Real const r = moments.rho;
        amrex::Real const ux = moments.ux;
        amrex::Real const uy = moments.uy;
        amrex::Real const uz = moments.uz;
        unsigned long long bad =
            !(amrex::Math::isfinite(r) && amrex::Math::isfinite(ux) &&
              amrex::Math::isfinite(uy) && amrex::Math::isfinite(uz));
        amrex::Real min_f = std::numeric_limits<amrex::Real>::max();
        for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
          amrex::Real const fq = values[q];
          if (amrex::Math::isfinite(fq)) {
            min_f = amrex::min(min_f, fq);
          } else {
            ++bad;
          }
        }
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
  amrex::Real const cells = static_cast<amrex::Real>(geom.Domain().numPts());
  amrex::Print() << std::setprecision(17)
                 << "LBM_METRICS step=" << solver.Step()
                 << " time=" << solver.Time()
                 << " cells=" << geom.Domain().numPts()
                 << " mean_rho=" << sums[0] / cells
                 << " mean_kinetic=" << sums[1] / cells
                 << " nonfinite=" << nonfinite << " min_rho=" << minimums[0]
                 << " min_f=" << minimums[1] << '\n';
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      nonfinite == 0 && minimums[0] > amrex::Real(0.0) &&
          minimums[1] > amrex::Real(0.0),
      "LBM state has a nonfinite or nonpositive density or population.");
}

} // namespace lbm3d
