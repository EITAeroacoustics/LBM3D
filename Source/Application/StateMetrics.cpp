#include "StateMetrics.H"

#include <CompositeMetrics.H>
#include <LBM3D.H>
#include <PhysicalStateDiagnostics.H>

#include <AMReX.H>
#include <AMReX_Print.H>

#include <iomanip>
#include <sstream>
#include <string>

namespace lbm3d {

namespace {

void RequireValidState(PhysicalStateCheck const& result) {
  if (result.Valid()) {
    return;
  }
  std::string const level_detail =
      result.level >= 0 ? " level=" + std::to_string(result.level) : "";
  std::string const first_invalid =
      result.first_located
          ? " first_invalid=" + std::to_string(result.first_cell[0]) + "," +
                std::to_string(result.first_cell[1]) + "," +
                std::to_string(result.first_cell[2]) +
                " q=" + std::to_string(result.first_direction)
          : " first_invalid=not_located";
  amrex::Abort("Final LBM state has nonfinite or nonpositive populations, "
               "or invalid density/velocity. step=" +
               std::to_string(result.step) + level_detail + " invalid_cells=" +
               std::to_string(result.invalid_cells) + first_invalid +
               "; inspect the last step and its boundary or correction "
               "inputs.");
}

} // namespace

void ValidateFinalState(LBM3D const& solver) {
  RequireValidState(CheckPhysicalState(solver));
}

CompositeMoments CheckedCompositeMoments(CompositeStateSampler const& sampler) {
  auto const moments = sampler.Moments();
  if (!moments.Valid()) {
    RequireValidState(sampler.CheckState());
    amrex::Abort("Invalid composite metrics without a located invalid cell.");
  }
  return moments;
}

void PrintMachPeak(int step, double max_ma, MachPeak const& peak) {
  if (peak.level < 0)
    return;
  amrex::Print() << std::setprecision(17) << "LBM_MACH_PEAK step=" << step
                 << " max_ma=" << max_ma << " level=" << peak.level
                 << " level_step=" << peak.level_step << " rank=" << peak.rank
                 << " cell=" << peak.cell[0] << ',' << peak.cell[1] << ','
                 << peak.cell[2] << " position=" << peak.position[0] << ','
                 << peak.position[1] << ',' << peak.position[2] << '\n';
}

double PrintStateMetrics(LBM3D const& solver) {
  PhysicalStateMetrics const metrics = ReducePhysicalStateMetrics(solver);
  if (!metrics.Valid()) {
    std::ostringstream message;
    message << std::setprecision(17)
            << "LBM state has a nonfinite or nonpositive density or "
               "population. step="
            << solver.Step() << " nonfinite=" << metrics.nonfinite
            << " min_rho=" << metrics.min_rho << " min_f=" << metrics.min_f
            << "; inspect collision, boundary and correction inputs.";
    amrex::Abort(message.str());
  }
  amrex::Print() << std::setprecision(17)
                 << "LBM_METRICS step=" << solver.Step()
                 << " time=" << solver.Time()
                 << " cells=" << metrics.valid_cells
                 << " mean_rho=" << metrics.mean_rho
                 << " mean_kinetic=" << metrics.mean_kinetic
                 << " nonfinite=" << metrics.nonfinite
                 << " min_rho=" << metrics.min_rho << " min_f=" << metrics.min_f
                 << " max_ma=" << metrics.max_ma << '\n';
  PrintMachPeak(solver.Step(), metrics.max_ma, metrics.peak);
  auto const h = solver.DomainGeometry().CellSizeArray();
  return metrics.mean_rho * metrics.valid_cells * h[0] * h[1] * h[2];
}

} // namespace lbm3d
