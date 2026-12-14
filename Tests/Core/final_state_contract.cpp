#include "TestMesh.H"

#include <CaseData.H>
#include <CompositeMetrics.H>
#include <GridLayout.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <RunDiagnostics.H>
#include <StateMetrics.H>

#include <AMReX.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>

#include <limits>
#include <string>
#include <utility>

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    std::string mode;
    amrex::ParmParse("test").get("mode", mode);
    auto mesh = ReadTestMesh();
    lbm3d::CaseDefinition definition;
    definition.initial_condition = [](lbm3d::InitialStateWriter& writer) {
      writer.Fill([] AMREX_GPU_DEVICE(int, int, int) noexcept {
        return lbm3d::MacroscopicState{1.0, 0.0, 0.0, 0.0};
      });
    };
    lbm3d::GridLayout layout = mesh.layout;
    if (mode == "partial_metrics") {
      amrex::Box partial = mesh.geometry.Domain();
      partial.setBig(0, partial.smallEnd(0) + partial.length(0) / 2 - 1);
      amrex::BoxArray boxes(partial);
      layout = {boxes, amrex::DistributionMapping(boxes), false};
    }
    lbm3d::LBM3D solver(0.06, std::move(definition), mesh.geometry,
                        std::move(layout));
    lbm3d::RunDiagnostics diagnostics{lbm3d::DiagnosticsConfig(mesh.geometry)};
    solver.InitData();
    if (mode == "valid_composite" || mode == "invalid_composite") {
      lbm3d::CaseDefinition second_definition;
      second_definition.initial_condition =
          [](lbm3d::InitialStateWriter& writer) {
            writer.Fill([] AMREX_GPU_DEVICE(int, int, int) noexcept {
              return lbm3d::MacroscopicState{1.0, 0.0, 0.0, 0.0};
            });
          };
      lbm3d::LBM3D second(0.06, std::move(second_definition), mesh.geometry,
                          mesh.layout);
      second.InitData();
      solver.AdvanceOneStep();
      second.AdvanceOneStep();
      if (mode == "invalid_composite" &&
          amrex::ParallelDescriptor::MyProc() == 1) {
        auto& distribution =
            const_cast<lbm3d::DistributionFab&>(second.DistributionState());
        bool injected = false;
        for (amrex::MFIter mfi(distribution, false); mfi.isValid(); ++mfi) {
          amrex::Box const box = mfi.validbox();
          amrex::IntVect const cell = box.smallEnd();
          auto const state = distribution[mfi].array();
          lbm3d::Population const invalid =
              lbm3d::EncodePopulation(-0.01, 1.0 / 3.0);
          amrex::ParallelFor(
              amrex::Box(cell, cell),
              [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                state(i, j, k, 0) = invalid;
              });
          injected = true;
          break;
        }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(injected,
                                         "Rank 1 needs a local test box.");
      }
      lbm3d::CompositeStateSampler sampler({&solver, &second},
                                           {amrex::BoxArray{}});
      lbm3d::ValidateCompositeState(sampler);
    } else if (mode == "partial_metrics") {
      lbm3d::PrintStateMetrics(solver);
    } else {
      solver.AdvanceOneStep();
      if (mode == "nonfinite" || mode == "negative") {
        // Inject a bad completed state through the test fixture only.
        auto& distribution =
            const_cast<lbm3d::DistributionFab&>(solver.DistributionState());
        for (amrex::MFIter mfi(distribution, false); mfi.isValid(); ++mfi) {
          amrex::IntVect const cell(0);
          if (!mfi.validbox().contains(cell)) {
            continue;
          }
          auto const state = distribution[mfi].array();
          lbm3d::Population const invalid =
              mode == "nonfinite"
                  ? std::numeric_limits<lbm3d::Population>::quiet_NaN()
                  : lbm3d::EncodePopulation(-0.01, 1.0 / 3.0);
          amrex::ParallelFor(
              amrex::Box(cell, cell),
              [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                state(i, j, k, 0) = invalid;
              });
        }
      } else {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(mode == "valid", "Unknown test mode.");
      }
      diagnostics.Finish(solver);
    }
  }
  amrex::Finalize();
}
