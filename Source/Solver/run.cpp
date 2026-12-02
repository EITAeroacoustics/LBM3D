#include "CasePackage.H"
#include "SamplePlane.H"
#include "StateMetrics.H"
#include "StateStream.H"
#include "StateSummary.H"

#include <Driver.H>
#include <InitialStateWriter.H>
#include <SolverInput.H>

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_Gpu.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <cstdlib>
#include <functional>
#include <ostream>
#include <string>
#include <utility>

namespace {

lbm3d::GridLayout SelectGridLayout(lbm3d::LoadedCasePackage const& package) {
  bool use_mapping = package.recommended_rank_signatures.size() ==
                     amrex::ParallelDescriptor::NProcs();
  if (use_mapping) {
    int const rank = amrex::ParallelDescriptor::MyProc();
    use_mapping = package.recommended_rank_signatures[rank] ==
                  lbm3d::CurrentRankSignature();
    amrex::ParallelDescriptor::ReduceBoolAnd(use_mapping);
  }
  amrex::DistributionMapping mapping =
      use_mapping ? amrex::DistributionMapping(package.recommended_mapping)
                  : amrex::DistributionMapping(package.boxes);
  amrex::Print() << "CASE PACKAGE mapping="
                 << (use_mapping ? "recommended" : "remapped") << '\n';
  return {package.boxes, std::move(mapping), package.prob_lo, package.prob_hi};
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    std::string directory;
    amrex::ParmParse("package").get("path", directory);
    auto package = lbm3d::ReadCasePackage(directory);
    auto layout = SelectGridLayout(package);
    lbm3d::CaseDefinition definition;
    definition.boundary = package.boundary;
    definition.uniform_body_force = package.uniform_body_force;
    definition.initial_condition =
        [directory](lbm3d::InitialStateWriter& writer) {
          amrex::MultiFab macro_field(
              writer.GridBoxes(), writer.GridMapping(), 4, 0,
              amrex::MFInfo().SetArena(amrex::The_Cpu_Arena()));
          lbm3d::ReadInitialMacros(directory, macro_field);
          writer.FillFromMacroField(macro_field);
        };
    auto parameters = lbm3d::ReadSolverParameters(package.nu);
    amrex::ParmParse lbm_pp("lbm3d");
    int metrics_interval = 0;
    bool field_summary = false;
    bool timing = false;
    std::string sample_plane_path;
    int sample_plane_axis = 1;
    int sample_plane_index = 0;
    lbm_pp.query("metrics_interval", metrics_interval);
    lbm_pp.query("field_summary", field_summary);
    lbm_pp.query("timing", timing);
    lbm_pp.query("sample_plane_path", sample_plane_path);
    lbm_pp.query("sample_plane_axis", sample_plane_axis);
    lbm_pp.query("sample_plane_index", sample_plane_index);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        metrics_interval >= 0, "lbm3d.metrics_interval must be nonnegative.");
    lbm3d::Driver driver(parameters, std::move(definition), std::move(layout));
    double measured_start = 0.0;
    int last_metrics_step = -1;
    std::function<void(lbm3d::LBM3D const&)> observe_step;
    if (timing || metrics_interval > 0) {
      observe_step = [&](lbm3d::LBM3D const& solver) {
        int const step = solver.Step();
        if (timing && step == 10) {
          amrex::Gpu::streamSynchronizeAll();
          amrex::ParallelDescriptor::Barrier();
          amrex::Print() << "LBM_TIMING_START step=10" << std::endl;
          amrex::ParallelDescriptor::Barrier();
          measured_start = amrex::second();
        } else if (timing && step == 60) {
          amrex::Gpu::streamSynchronizeAll();
          double elapsed = amrex::second() - measured_start;
          amrex::ParallelDescriptor::ReduceRealMax(elapsed);
          amrex::Print() << "LBM_BASELINE_TIMING steps=50 elapsed_max_s="
                         << elapsed << " sec_per_step=" << elapsed / 50.0
                         << '\n';
        }
        if (metrics_interval > 0 &&
            (step == 1 || step % metrics_interval == 0)) {
          lbm3d::PrintStateMetrics(solver);
          last_metrics_step = step;
        }
      };
    }
    driver.Run(observe_step);
    auto const& solver = driver.Solver();
    if (metrics_interval > 0 && solver.Step() != last_metrics_step) {
      lbm3d::PrintStateMetrics(solver);
    }
    if (field_summary) {
      lbm3d::PrintStateSummary(solver);
    }
    if (!sample_plane_path.empty()) {
      lbm3d::WriteSamplePlane(solver, sample_plane_axis, sample_plane_index,
                              sample_plane_path);
    }
    if (std::getenv("LBM_FIELD_FIFO") != nullptr) {
      lbm3d::StreamStateToFifo(solver);
    }
    amrex::Print() << "LBM_PRECISION real_bytes=" << sizeof(amrex::Real)
                   << '\n';
    amrex::Print() << "CASE PACKAGE completed step=" << driver.Solver().Step()
                   << " time=" << driver.Solver().Time() << '\n';
  }
  amrex::Finalize();
  return 0;
}
