#include "CompositeMetrics.H"
#include "CoverageMask.H"

#include <D3Q19.H>
#include <LBM3D.H>

#include <AMReX_ParReduce.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelDescriptor.H>

namespace lbm3d {

namespace {

std::array<amrex::Real, 5> LocalMoments(LBM3D const& solver,
                                        amrex::BoxArray const* excluded) {
  auto const& distribution = solver.DistributionState();
  auto const arrays = distribution.const_arrays();
  auto const reader = solver.MakePhysicalPopulationReader();
  amrex::iMultiFab mask(distribution.boxArray(), distribution.DistributionMap(),
                        1, 0);
  FillCoveredCellMask(mask, excluded);
  auto const covered = mask.const_arrays();
  amrex::GpuArray<int, d3q19::ndir> cx{};
  amrex::GpuArray<int, d3q19::ndir> cy{};
  amrex::GpuArray<int, d3q19::ndir> cz{};
  for (int q = 0; q < d3q19::ndir; ++q) {
    cx[q] = d3q19::cx[q];
    cy[q] = d3q19::cy[q];
    cz[q] = d3q19::cz[q];
  }
  auto const sums = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum,
                      amrex::ReduceOpSum, amrex::ReduceOpSum,
                      amrex::ReduceOpSum>{},
      amrex::TypeList<amrex::Real, amrex::Real, amrex::Real, amrex::Real,
                      amrex::Real>{},
      distribution, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
          -> amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Real, amrex::Real,
                             amrex::Real> {
        if (covered[box](i, j, k) != 0) {
          return {0.0, 0.0, 0.0, 0.0, 0.0};
        }
        amrex::Real mass = 0.0;
        amrex::Real momentum_x = 0.0;
        amrex::Real momentum_y = 0.0;
        amrex::Real momentum_z = 0.0;
        for (int q = 0; q < d3q19::ndir; ++q) {
          amrex::Real const population = reader.Read(arrays[box], i, j, k, q);
          mass += population;
          momentum_x += cx[q] * population;
          momentum_y += cy[q] * population;
          momentum_z += cz[q] * population;
        }
        amrex::Real const kinetic = mass > 0.0 ? 0.5 *
                                                     (momentum_x * momentum_x +
                                                      momentum_y * momentum_y +
                                                      momentum_z * momentum_z) /
                                                     mass
                                               : 0.0;
        return {mass, momentum_x, momentum_y, momentum_z, kinetic};
      });
  amrex::Real volume = 1.0;
  for (int d = 0; d < 3; ++d) {
    volume *= solver.DomainGeometry().CellSize(d);
  }
  return {amrex::get<0>(sums) * volume, amrex::get<1>(sums) * volume,
          amrex::get<2>(sums) * volume, amrex::get<3>(sums) * volume,
          amrex::get<4>(sums) * volume};
}

} // namespace

CompositeMoments
ComputeCompositeMoments(std::vector<LBM3D const*> const& levels,
                        std::vector<amrex::BoxArray> const& covered_regions) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      levels.size() >= 2 && levels.size() == covered_regions.size() + 1,
      "Composite metrics require one covered region per parent level.");
  amrex::Real totals[5]{};
  for (std::size_t level = 0; level < levels.size(); ++level) {
    amrex::BoxArray const* excluded =
        level < covered_regions.size() ? &covered_regions[level] : nullptr;
    auto const moments = LocalMoments(*levels[level], excluded);
    for (int component = 0; component < 5; ++component) {
      totals[component] += moments[component];
    }
  }
  MPI_Comm const communicator = amrex::ParallelContext::CommunicatorSub();
  auto const type = amrex::ParallelDescriptor::Mpi_typemap<amrex::Real>::type();
  BL_MPI_REQUIRE(
      MPI_Allreduce(MPI_IN_PLACE, totals, 5, type, MPI_SUM, communicator));
  return {totals[0], {totals[1], totals[2], totals[3]}, totals[4]};
}

CompositeMoments ComputeCompositeMoments(LBM3D const& coarse, LBM3D const& fine,
                                         amrex::Box const& coarse_region) {
  return ComputeCompositeMoments(
      std::vector<LBM3D const*>{&coarse, &fine},
      std::vector<amrex::BoxArray>{amrex::BoxArray(coarse_region)});
}

CompositeMoments
ComputeCompositeMoments(std::vector<LBM3D const*> const& levels,
                        std::vector<amrex::Box> const& covered_regions) {
  std::vector<amrex::BoxArray> footprints;
  footprints.reserve(covered_regions.size());
  for (auto const& region : covered_regions) {
    footprints.emplace_back(region);
  }
  return ComputeCompositeMoments(levels, footprints);
}

} // namespace lbm3d
