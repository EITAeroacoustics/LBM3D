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
#include <iomanip>
#include <memory>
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
  return {package.boxes, std::move(mapping)};
}

amrex::Geometry CaseGeometry(lbm3d::LoadedCasePackage const& package) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!package.boxes.empty(),
                                   "Case package has no grid boxes.");
  amrex::Array<int, 3> periodic{};
  for (int d = 0; d < 3; ++d) {
    periodic[d] = package.boundary.lo[d] == lbm3d::BoundaryCondition::Periodic;
  }
  amrex::RealBox bounds(package.prob_lo, package.prob_hi);
  return {package.boxes.minimalBox(), bounds, 0, periodic};
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    std::string directory;
    amrex::ParmParse("package").get("path", directory);
    auto package = lbm3d::ReadCasePackage(directory);
    auto layout = SelectGridLayout(package);
    auto geometry = CaseGeometry(package);
    amrex::AmrInfo mesh_info;
    mesh_info.blocking_factor = {package.blocking_factor};
    mesh_info.max_grid_size = {package.max_grid_size};
    auto initial_macros = std::make_shared<amrex::MultiFab>(
        layout.boxes, layout.mapping, 4, 0,
        amrex::MFInfo().SetArena(amrex::The_Cpu_Arena()));
    lbm3d::ReadInitialMacros(directory, *initial_macros);
    lbm3d::CaseDefinition definition;
    definition.boundary = package.boundary;
    definition.uniform_body_force = package.uniform_body_force;
    definition.initial_condition = [initial_macros = std::move(initial_macros)](
                                       lbm3d::InitialStateWriter& writer) {
      writer.FillFromMacroField(*initial_macros);
    };
    auto parameters = lbm3d::ReadSolverParameters();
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
    lbm3d::Driver driver(parameters, std::move(definition), geometry, mesh_info,
                         std::move(layout));
    amrex::Print() << std::setprecision(17) << "LBM_RUN package=" << directory
                   << " version=" << package.version
                   << " ranks=" << amrex::ParallelDescriptor::NProcs()
                   << " boxes=" << package.boxes.size()
                   << " cells=" << geometry.Domain().length(0) << ','
                   << geometry.Domain().length(1) << ','
                   << geometry.Domain().length(2)
                   << " blocking_factor=" << package.blocking_factor[0] << ','
                   << package.blocking_factor[1] << ','
                   << package.blocking_factor[2]
                   << " max_grid_size=" << package.max_grid_size[0] << ','
                   << package.max_grid_size[1] << ','
                   << package.max_grid_size[2]
                   << " prob_lo=" << package.prob_lo[0] << ','
                   << package.prob_lo[1] << ',' << package.prob_lo[2]
                   << " prob_hi=" << package.prob_hi[0] << ','
                   << package.prob_hi[1] << ',' << package.prob_hi[2]
                   << " boundary=";
    for (int d = 0; d < 3; ++d) {
      amrex::Print() << static_cast<int>(package.boundary.lo[d]) << ','
                     << static_cast<int>(package.boundary.hi[d])
                     << (d == 2 ? ' ' : ',');
    }
    amrex::Print() << "force=" << package.uniform_body_force.x << ','
                   << package.uniform_body_force.y << ','
                   << package.uniform_body_force.z << " nu=" << parameters.nu
                   << " dt=" << driver.Solver().TimeStep()
                   << " tau=" << driver.Solver().RelaxationTime()
                   << " metrics_interval=" << metrics_interval
                   << " field_summary=" << field_summary << " timing=" << timing
                   << '\n';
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
