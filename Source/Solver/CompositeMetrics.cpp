#include "CompositeMetrics.H"
#include "CompositeMetricsPlan.H"
#include "CoveredCellPlan.H"
#include "PhysicalStateDiagnosticsPlan.H"

#include <FixedHierarchyDriver.H>
#include <LBM3D.H>
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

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

template <typename IsCovered>
std::array<amrex::Real, 5> ReduceMoments(LBM3D const& solver,
                                         IsCovered is_covered) {
  auto const& distribution = solver.DistributionState();
  auto const arrays = distribution.const_arrays();
  auto const reader = solver.MakePhysicalPopulationReader();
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
        if (is_covered(box, i, j, k)) {
          return {0.0, 0.0, 0.0, 0.0, 0.0};
        }
        auto const moments = reader.ReadMoments(arrays[box], box, i, j, k);
        amrex::Real const momentum_x = moments.rho * moments.ux;
        amrex::Real const momentum_y = moments.rho * moments.uy;
        amrex::Real const momentum_z = moments.rho * moments.uz;
        amrex::Real const kinetic =
            0.5 * (momentum_x * moments.ux + momentum_y * moments.uy +
                   momentum_z * moments.uz);
        return {moments.rho, momentum_x, momentum_y, momentum_z, kinetic};
      });
  amrex::Real volume = 1.0;
  for (int d = 0; d < 3; ++d) {
    volume *= solver.DomainGeometry().CellSize(d);
  }
  return {amrex::get<0>(sums) * volume, amrex::get<1>(sums) * volume,
          amrex::get<2>(sums) * volume, amrex::get<3>(sums) * volume,
          amrex::get<4>(sums) * volume};
}

std::array<amrex::Real, 5> LocalMoments(LBM3D const& solver,
                                        CoveredCellPlan const* covered) {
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
  for (std::size_t level = 0; level < levels.size(); ++level) {
    auto const moments = LocalMoments(*levels[level], covered_plans[level]);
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
