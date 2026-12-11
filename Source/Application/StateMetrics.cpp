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

void ValidateCompositeState(CompositeStateSampler const& sampler) {
  RequireValidState(sampler.CheckState());
}

void PrintStateMetrics(LBM3D const& solver) {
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
                 << '\n';
}

} // namespace lbm3d
