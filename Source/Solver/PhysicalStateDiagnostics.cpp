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

#include <cmath>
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

// Order by (k, j) first and then (i, q). Each key uses at most two int
// extents, even when the full logical volume of a sparse level exceeds Long.
void LocateFirstInvalid(LBM3D const& solver, CoveredCellPlan const* plan,
                        PhysicalStateCheck& result) {
  using amrex::Long;
  constexpr Long missing = std::numeric_limits<Long>::max();
  constexpr Long directions = d3q19::ndir + 1;
  auto const& distribution = solver.DistributionState();
  auto const stored = distribution.const_arrays();
  auto const physical = solver.MakePhysicalPopulationReader();
  auto const covered = plan ? plan->View() : CoveredCellPlan::DeviceView{};
  bool const masked = plan != nullptr;
  auto const invalid_direction = [=] AMREX_GPU_DEVICE(int box, int i, int j,
                                                      int k) noexcept {
    if (masked && covered(box, i, j, k))
      return -1;
    amrex::Real values[d3q19::ndir];
    physical.ReadCell(stored[box], i, j, k, values);
    if (detail::ValidPhysicalCell(values, physical, box, i, j, k))
      return -1;
    for (int q = 0; q < d3q19::ndir; ++q)
      if (!amrex::Math::isfinite(values[q]) || values[q] <= 0.0)
        return q;
    return d3q19::ndir; // Positive populations but invalid moments.
  };

  auto const& domain = solver.DomainGeometry().Domain();
  int const lo_x = domain.smallEnd(0);
  int const lo_y = domain.smallEnd(1);
  int const lo_z = domain.smallEnd(2);
  Long const ny = domain.length(1);
  Long const local_row = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpMin>{}, amrex::TypeList<Long>{},
      distribution, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> amrex::GpuTuple<Long> {
        return {invalid_direction(box, i, j, k) < 0
                    ? missing
                    : (Long(k) - lo_z) * ny + (Long(j) - lo_y)};
      });
  auto const type = amrex::ParallelDescriptor::Mpi_typemap<Long>::type();
  auto const comm = amrex::ParallelContext::CommunicatorSub();
  Long row = missing;
  BL_MPI_REQUIRE(MPI_Allreduce(&local_row, &row, 1, type, MPI_MIN, comm));
  if (row == missing)
    return;

  // Revisit only local segments of the selected row on candidate ranks.
  int const y = lo_y + static_cast<int>(row % ny);
  int const z = lo_z + static_cast<int>(row / ny);
  Long slot = missing;
  if (local_row == row) {
    auto line = domain;
    line.setRange(1, y);
    line.setRange(2, z);
    amrex::ReduceOps<amrex::ReduceOpMin> op;
    amrex::ReduceData<Long> data(op);
    auto const& grids = distribution.IndexArray();
    for (int box = 0; box < static_cast<int>(grids.size()); ++box) {
      auto const segment = distribution.boxArray()[grids[box]] & line;
      if (!segment.ok())
        continue;
      op.eval(segment, data,
              [=] AMREX_GPU_DEVICE(int i, int j,
                                   int k) noexcept -> amrex::GpuTuple<Long> {
                int const q = invalid_direction(box, i, j, k);
                return {q < 0 ? missing : (Long(i) - lo_x) * directions + q};
              });
    }
    slot = amrex::get<0>(data.value());
  }
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &slot, 1, type, MPI_MIN, comm));
  if (slot != missing) {
    result.first_cell = {lo_x + static_cast<int>(slot / directions), y, z};
    result.first_direction = static_cast<int>(slot % directions);
    result.first_located = true;
  }
}

} // namespace

MachPeak
detail::LocateMachPeak(std::vector<LBM3D const*> const& levels,
                       std::vector<CoveredCellPlan const*> const& covered_plans,
                       int candidate, amrex::Real speed_sq) {
  using amrex::Long;
  namespace context = amrex::ParallelContext;
  constexpr Long stride = Long{1} << 31;
  constexpr Long none = std::numeric_limits<Long>::max();
  Long key = none;
  Long offset = none;
  if (candidate >= 0) {
    auto const& solver = *levels[candidate];
    auto const& distribution = solver.DistributionState();
    auto const arrays = distribution.const_arrays();
    auto const reader = solver.MakePhysicalPopulationReader();
    auto const* plan = covered_plans[candidate];
    auto const covered = plan ? plan->View() : CoveredCellPlan::DeviceView{};
    bool const masked = plan != nullptr;
    // Match the original squared speed directly, without squaring a rounded
    // Mach number. Do not use a global cell ID: sparse fine domains can be
    // much larger than the actual set of valid cells.
    auto const matches = [=] AMREX_GPU_DEVICE(int box, int i, int j,
                                              int k) noexcept {
      if (masked && covered(box, i, j, k))
        return false;
      auto const m = reader.ReadMoments(arrays[box], box, i, j, k);
      return m.ux * m.ux + m.uy * m.uy + m.uz * m.uz == speed_sq;
    };
    constexpr int missing = std::numeric_limits<int>::max();
    int const local = amrex::ParReduce(
        amrex::TypeList<amrex::ReduceOpMin>{}, amrex::TypeList<int>{},
        distribution, amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(int box, int i, int j,
                             int k) noexcept -> amrex::GpuTuple<int> {
          return {matches(box, i, j, k) ? box : missing};
        });
    if (local != missing) {
      // AMReX IndexArray is sorted by global grid ID. Break ties in each
      // grid by the cell offset within the valid box (x varies fastest).
      int const grid = distribution.IndexArray()[local];
      amrex::Box const box = distribution.boxArray()[grid];
      amrex::ReduceOps<amrex::ReduceOpMin> op;
      amrex::ReduceData<Long> data(op);
      op.eval(box, data,
              [=] AMREX_GPU_DEVICE(int i, int j,
                                   int k) noexcept -> amrex::GpuTuple<Long> {
                return {matches(local, i, j, k)
                            ? box.index(amrex::IntVect(i, j, k))
                            : none};
              });
      offset = amrex::get<0>(data.value());
      key = (Long(levels.size()) - 1 - candidate) * stride + grid;
    }
  }
  // Fixed-size traffic even for many levels: select the finest level and
  // first global box, then share one offset from its actual AMReX owner.
  auto const type = amrex::ParallelDescriptor::Mpi_typemap<Long>::type();
  auto const comm = context::CommunicatorSub();
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &key, 1, type, MPI_MIN, comm));
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(key != none,
                                   "Cannot locate sampled Mach maximum.");
  MachPeak peak;
  peak.level =
      static_cast<int>(levels.size()) - 1 - static_cast<int>(key / stride);
  auto const& solver = *levels[peak.level];
  auto const& distribution = solver.DistributionState();
  int const grid = static_cast<int>(key % stride);
  peak.rank = distribution.DistributionMap()[grid];
  amrex::ParallelDescriptor::Bcast(
      &offset, 1, context::global_to_local_rank(peak.rank), comm);
  amrex::Box const box = distribution.boxArray()[grid];
  AMREX_ALWAYS_ASSERT(offset >= 0 && offset < box.numPts());
  auto const cell = box.atOffset(offset);
  auto const& geometry = solver.DomainGeometry();
  peak.level_step = solver.Step();
  for (int d = 0; d < 3; ++d) {
    peak.cell[d] = cell[d];
    peak.position[d] =
        geometry.ProbLo(d) +
        (cell[d] - geometry.Domain().smallEnd(d) + 0.5) * geometry.CellSize(d);
  }
  return peak;
}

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
    LocateFirstInvalid(solver, covered_plans[level], result);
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
                      amrex::ReduceOpSum, amrex::ReduceOpMin>{},
      amrex::TypeList<amrex::Real, amrex::Real, amrex::Real, amrex::Real,
                      unsigned long long, amrex::Real>{},
      distribution, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
          -> amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Real, amrex::Real,
                             unsigned long long, amrex::Real> {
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
          return {amrex::Real(0.0),
                  amrex::Real(0.0),
                  std::numeric_limits<amrex::Real>::max(),
                  min_f,
                  bad,
                  amrex::Real(0.0)};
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
        amrex::Real const speed_sq =
            bad == 0 ? ux * ux + uy * uy + uz * uz : amrex::Real(0.0);
        amrex::Real const kinetic = amrex::Real(0.5) * mass * speed_sq;
        amrex::Real const min_rho =
            amrex::Math::isfinite(rho)
                ? rho
                : std::numeric_limits<amrex::Real>::max();
        return {mass, kinetic, min_rho, min_f, bad, -speed_sq};
      });
  amrex::Real sums[2] = {amrex::get<0>(reduced), amrex::get<1>(reduced)};
  // Negate squared speed to share the existing MPI_MIN across ranks.
  amrex::Real minimums[3] = {amrex::get<2>(reduced), amrex::get<3>(reduced),
                             amrex::get<5>(reduced)};
  auto const local_speed_sq = -minimums[2];
  unsigned long long nonfinite = amrex::get<4>(reduced);
  MPI_Comm const communicator = amrex::ParallelContext::CommunicatorSub();
  auto const real_type =
      amrex::ParallelDescriptor::Mpi_typemap<amrex::Real>::type();
  BL_MPI_REQUIRE(
      MPI_Allreduce(MPI_IN_PLACE, sums, 2, real_type, MPI_SUM, communicator));
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, minimums, 3, real_type, MPI_MIN,
                               communicator));
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &nonfinite, 1,
                               MPI_UNSIGNED_LONG_LONG, MPI_SUM, communicator));
  amrex::Long const valid_cells = distribution.boxArray().numPts();
  amrex::Real const cells = static_cast<amrex::Real>(valid_cells);
  PhysicalStateMetrics metrics{valid_cells,
                               sums[0] / cells,
                               sums[1] / cells,
                               nonfinite,
                               minimums[0],
                               minimums[1],
                               std::sqrt(-amrex::Real(3.0) * minimums[2])};
  if (metrics.Valid() && metrics.max_ma >= MachPeak::limit)
    metrics.peak = detail::LocateMachPeak(
        {&solver}, {nullptr}, local_speed_sq == -minimums[2] ? 0 : -1,
        -minimums[2]);
  return metrics;
}

} // namespace lbm3d
