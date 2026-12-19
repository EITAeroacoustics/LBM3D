#include "CompositeMetrics.H"
#include "CompositeMetricsPlan.H"
#include "CoveredCellPlan.H"
#include "PhysicalStateDiagnosticsPlan.H"

#include <FixedHierarchyDriver.H>
#include <LBM3D.H>
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_Math.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <utility>

namespace lbm3d {

namespace {

std::vector<LBM3D const*>
HierarchyLevels(FixedHierarchyDriver const& hierarchy) {
  std::vector<LBM3D const*> levels;
  levels.reserve(hierarchy.LevelCount());
  for (int level = 0; level < hierarchy.LevelCount(); ++level) {
    levels.push_back(&hierarchy.Level(level));
  }
  return levels;
}

struct LocalMetrics {
  std::array<amrex::Real, 5> integrals;
  std::array<amrex::Real, 3> minima;
};

template <typename IsCovered>
LocalMetrics ReduceMoments(LBM3D const& solver, IsCovered is_covered) {
  using Real = amrex::Real;
  using Sum = amrex::ReduceOpSum;
  using Min = amrex::ReduceOpMin;
  auto const& distribution = solver.DistributionState();
  auto const arrays = distribution.const_arrays();
  auto const reader = solver.MakePhysicalPopulationReader();
  Real constexpr neutral = std::numeric_limits<Real>::max();
  auto const sums = amrex::ParReduce(
      amrex::TypeList<Sum, Sum, Sum, Sum, Sum, Min, Min, Min>{},
      amrex::TypeList<Real, Real, Real, Real, Real, Real, Real, Real>{},
      distribution, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
          -> amrex::GpuTuple<Real, Real, Real, Real, Real, Real, Real, Real> {
        if (is_covered(box, i, j, k)) {
          return {0., 0., 0., 0., 0., neutral, neutral, 0.};
        }
        // Zero minima flag invalid cells across all ranks. Do not divide by a
        // bad density or rely on floating-point MPI_MIN propagating NaNs.
        Real values[d3q19::ndir];
        reader.ReadCell(arrays[box], i, j, k, values);
        Real min_f = neutral;
        for (int q = 0; q < d3q19::ndir; ++q) {
          if (!amrex::Math::isfinite(values[q]) || values[q] <= 0.)
            return {0., 0., 0., 0., 0., 0., 0., 0.};
          min_f = amrex::min(min_f, values[q]);
        }
        auto const moments = reader.MomentsFrom(values, box, i, j, k);
        if (!amrex::Math::isfinite(moments.rho) || moments.rho <= 0. ||
            !amrex::Math::isfinite(moments.ux) ||
            !amrex::Math::isfinite(moments.uy) ||
            !amrex::Math::isfinite(moments.uz))
          return {0., 0., 0., 0., 0., 0., 0., 0.};
        Real const speed_sq = moments.ux * moments.ux +
                              moments.uy * moments.uy + moments.uz * moments.uz;
        amrex::Real const momentum_x = moments.rho * moments.ux;
        amrex::Real const momentum_y = moments.rho * moments.uy;
        amrex::Real const momentum_z = moments.rho * moments.uz;
        amrex::Real const kinetic =
            0.5 * (momentum_x * moments.ux + momentum_y * moments.uy +
                   momentum_z * moments.uz);
        return {moments.rho, momentum_x,  momentum_y, momentum_z,
                kinetic,     moments.rho, min_f,      -speed_sq};
      });
  amrex::Real volume = 1.0;
  for (int d = 0; d < 3; ++d) {
    volume *= solver.DomainGeometry().CellSize(d);
  }
  return {{amrex::get<0>(sums) * volume, amrex::get<1>(sums) * volume,
           amrex::get<2>(sums) * volume, amrex::get<3>(sums) * volume,
           amrex::get<4>(sums) * volume},
          {amrex::get<5>(sums), amrex::get<6>(sums), amrex::get<7>(sums)}};
}

LocalMetrics LocalMoments(LBM3D const& solver, CoveredCellPlan const* covered) {
  if (covered == nullptr) {
    return ReduceMoments(
        solver,
        [] AMREX_GPU_DEVICE(int, int, int, int) noexcept { return false; });
  }
  return ReduceMoments(solver, covered->View());
}

} // namespace

CompositeMoments detail::ComputeCompositeMoments(
    std::vector<LBM3D const*> const& levels,
    std::vector<CoveredCellPlan const*> const& covered_plans) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      levels.size() >= 2 && levels.size() == covered_plans.size(),
      "Composite metrics require one covered region per parent level.");
  amrex::Real totals[5]{};
  constexpr auto neutral = std::numeric_limits<amrex::Real>::max();
  amrex::Real minima[3]{neutral, neutral, 0.};
  int candidate = -1;
  for (std::size_t level = 0; level < levels.size(); ++level) {
    auto const moments = LocalMoments(*levels[level], covered_plans[level]);
    if (moments.minima[2] <= minima[2])
      candidate = static_cast<int>(level);
    for (int component = 0; component < 5; ++component) {
      totals[component] += moments.integrals[component];
    }
    for (int component = 0; component < 3; ++component) {
      minima[component] =
          std::min(minima[component], moments.minima[component]);
    }
  }
  auto const local_speed_sq = -minima[2];
  MPI_Comm const communicator = amrex::ParallelContext::CommunicatorSub();
  auto const type = amrex::ParallelDescriptor::Mpi_typemap<amrex::Real>::type();
  BL_MPI_REQUIRE(
      MPI_Allreduce(MPI_IN_PLACE, totals, 5, type, MPI_SUM, communicator));
  BL_MPI_REQUIRE(
      MPI_Allreduce(MPI_IN_PLACE, minima, 3, type, MPI_MIN, communicator));
  CompositeMoments result{totals[0], {totals[1], totals[2], totals[3]},
                          totals[4], minima[0],
                          minima[1], std::sqrt(-3. * minima[2])};
  if (result.Valid() && result.max_ma >= MachPeak::limit)
    result.peak = detail::LocateMachPeak(
        levels, covered_plans, local_speed_sq == -minima[2] ? candidate : -1,
        -minima[2]);
  return result;
}

struct CompositeStateSampler::Impl {
  explicit Impl(std::vector<LBM3D const*> input_levels,
                std::vector<amrex::BoxArray> const& covered_regions)
      : levels(std::move(input_levels)) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        levels.size() >= 2 && levels.size() == covered_regions.size() + 1,
        "Composite metrics require one covered region per parent level.");
    owned_plans.reserve(covered_regions.size());
    plans.reserve(levels.size());
    for (std::size_t level = 0; level < covered_regions.size(); ++level) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          levels[level] != nullptr, "Composite diagnostics have a null level.");
      owned_plans.push_back(std::make_unique<CoveredCellPlan>(
          levels[level]->DistributionState(), covered_regions[level]));
      plans.push_back(owned_plans.back().get());
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        levels.back() != nullptr, "Composite diagnostics have a null level.");
    plans.push_back(nullptr);
  }

  std::vector<LBM3D const*> levels;
  std::vector<std::unique_ptr<CoveredCellPlan>> owned_plans;
  std::vector<CoveredCellPlan const*> plans;
};

CompositeStateSampler::CompositeStateSampler(
    FixedHierarchyDriver const& hierarchy)
    : CompositeStateSampler(HierarchyLevels(hierarchy),
                            hierarchy.CoveredRegions()) {}

CompositeStateSampler::CompositeStateSampler(
    std::vector<LBM3D const*> levels,
    std::vector<amrex::BoxArray> const& covered_regions)
    : m_impl(std::make_unique<Impl>(std::move(levels), covered_regions)) {}

CompositeStateSampler::~CompositeStateSampler() = default;

CompositeMoments CompositeStateSampler::Moments() const {
  return detail::ComputeCompositeMoments(m_impl->levels, m_impl->plans);
}

PhysicalStateCheck CompositeStateSampler::CheckState() const {
  return detail::CheckPhysicalStates(m_impl->levels, m_impl->plans);
}

CompositeMoments
ComputeCompositeMoments(std::vector<LBM3D const*> const& levels,
                        std::vector<amrex::BoxArray> const& covered_regions) {
  CompositeStateSampler sampler(levels, covered_regions);
  return sampler.Moments();
}

} // namespace lbm3d
