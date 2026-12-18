#include <CaseDefinition.H>
#include <D3Q19.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <cmath>
#include <memory>

namespace {

lbm3d::CaseDefinition MakeCase(amrex::BoxArray const& boxes,
                               amrex::DistributionMapping const& mapping,
                               amrex::Real strength) {
  lbm3d::CaseDefinition definition;
  definition.initial_condition = [](lbm3d::InitialStateWriter& writer) {
    writer.Fill([] AMREX_GPU_DEVICE(int, int, int) noexcept {
      return lbm3d::Moments{1.0, 0.0, 0.0, 0.0};
    });
  };
  definition.uniform_body_force.x = 1.e-4;
  if (strength >= 0.0) {
    amrex::BoxArray sponge_boxes(boxes[0]);
    auto coefficients = std::make_shared<amrex::MultiFab>(
        sponge_boxes,
        amrex::DistributionMapping(amrex::Vector<int>{mapping[0]}), 1, 0);
    coefficients->setVal(strength);
    definition.sponge_strength = std::move(coefficients);
    definition.sponge_reference =
        lbm3d::SpongeReferenceState{1.0, {0.0, 0.0, 0.0}};
  }
  return definition;
}

amrex::Real SampleUx(lbm3d::LBM3D const& solver, int x) {
  auto const& distribution = solver.DistributionState();
  auto const arrays = distribution.const_arrays();
  auto const physical = solver.MakePhysicalPopulationReader();
  amrex::Real local = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum>{}, amrex::TypeList<amrex::Real>{},
      distribution, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> amrex::GpuTuple<amrex::Real> {
        return {i == x && j == 1 && k == 1
                    ? physical.ReadMoments(arrays[box], box, i, j, k).ux
                    : 0.0};
      });
  amrex::ParallelDescriptor::ReduceRealSum(local);
  return local;
}

amrex::Long StoredMismatch(lbm3d::LBM3D const& first,
                           lbm3d::LBM3D const& second) {
  auto const& distribution = first.DistributionState();
  auto const a = distribution.const_arrays();
  auto const b = second.DistributionState().const_arrays();
  amrex::Long mismatch = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum>{}, amrex::TypeList<amrex::Long>{},
      distribution, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> amrex::GpuTuple<amrex::Long> {
        for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
          if (a[box](i, j, k, q) != b[box](i, j, k, q)) {
            return {1};
          }
        }
        return {0};
      });
  amrex::ParallelDescriptor::ReduceLongSum(mismatch);
  return mismatch;
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    amrex::Box const domain(amrex::IntVect(0),
                            amrex::IntVect(AMREX_D_DECL(15, 3, 3)));
    amrex::RealBox const bounds(0.0, 0.0, 0.0, 16.0, 4.0, 4.0);
    amrex::Array<int, 3> const periodic{1, 1, 1};
    amrex::Geometry const geometry(domain, bounds, 0, periodic);
    amrex::BoxArray boxes(domain);
    boxes.maxSize(4);
    amrex::DistributionMapping const mapping(boxes);
    auto make_solver = [&](amrex::Real strength) {
      return std::make_unique<lbm3d::LBM3D>(
          0.02, lbm3d::PhysicsParameters{}, MakeCase(boxes, mapping, strength),
          geometry, lbm3d::GridLayout{boxes, mapping});
    };
    auto plain = make_solver(-1.0);
    auto zero = make_solver(0.0);
    auto sponge = make_solver(0.15);
    plain->InitData();
    zero->InitData();
    sponge->InitData();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        StoredMismatch(*plain, *zero) == 0 &&
            std::abs(SampleUx(*sponge, 2)) < 1.e-7 &&
            std::abs(SampleUx(*sponge, 8)) < 1.e-7,
        "Zero sponge coefficients must preserve forced initial storage; "
        "positive sponge coefficients must start at the given macro velocity.");
    for (int step = 1; step <= 2; ++step) {
      plain->AdvanceOneStep();
      zero->AdvanceOneStep();
      sponge->AdvanceOneStep();
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          StoredMismatch(*plain, *zero) == 0,
          "Zero sponge coefficients must preserve Guo AA storage.");
      if (step == 1) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            std::abs(SampleUx(*sponge, 2)) < 1.e-7 &&
                std::abs(SampleUx(*sponge, 8) - 1.e-4) < 1.e-7,
            "Type II sponge cells must exclude Guo forcing while regular "
            "cells receive one physical impulse.");
      }
    }
    amrex::Print() << "SPONGE_FORCE_EXCLUSION passed ranks="
                   << amrex::ParallelDescriptor::NProcs() << '\n';
  }
  amrex::Finalize();
}
