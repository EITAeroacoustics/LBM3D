#include "TestMesh.H"

#include <CaseData.H>
#include <Driver.H>
#include <InitialStateWriter.H>
#include <PopulationStepCorrection.H>

#include <AMReX.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>

#include <utility>

namespace {

class NoOpCorrection final : public lbm3d::PopulationStepCorrection {
public:
  explicit NoOpCorrection(bool first_step_even)
      : m_expected_even(first_step_even) {}

  void Prepare(lbm3d::DistributionFab const& old_state,
               lbm3d::PhysicalPopulationReader const&, amrex::Real,
               bool old_step_even) override {
    AMREX_ALWAYS_ASSERT(old_state.nComp() == lbm3d::d3q19::ndir);
    AMREX_ALWAYS_ASSERT(m_prepared == m_applied);
    AMREX_ALWAYS_ASSERT(old_step_even == m_expected_even);
    m_prepared_even = old_step_even;
    ++m_prepared;
  }

  void Apply(lbm3d::DistributionFab& next_state, bool old_step_even) override {
    AMREX_ALWAYS_ASSERT(next_state.nComp() == lbm3d::d3q19::ndir);
    AMREX_ALWAYS_ASSERT(m_prepared == m_applied + 1);
    AMREX_ALWAYS_ASSERT(old_step_even == m_prepared_even);
    m_expected_even = !m_expected_even;
    ++m_applied;
  }

  int Applied() const { return m_applied; }

private:
  bool m_expected_even;
  bool m_prepared_even = false;
  int m_prepared = 0;
  int m_applied = 0;
};

lbm3d::CaseDefinition InitialCase() {
  lbm3d::CaseDefinition definition;
  definition.initial_condition = [](lbm3d::InitialStateWriter& writer) {
    writer.Fill([] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      return lbm3d::MacroscopicState{1.0 + 1.e-4 * (i + j + k), 0.001 * (i - 8),
                                     0.0007 * (j - 8), 0.0003 * (k - 8)};
    });
  };
  return definition;
}

amrex::Long CountDifferent(lbm3d::DistributionFab const& baseline,
                           lbm3d::DistributionFab const& corrected) {
  auto const ordinary = baseline.const_arrays();
  auto const hooked = corrected.const_arrays();
  auto const local = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum>{}, amrex::TypeList<amrex::Long>{},
      baseline, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> amrex::GpuTuple<amrex::Long> {
        for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
          if (ordinary[box](i, j, k, q) != hooked[box](i, j, k, q)) {
            return {1};
          }
        }
        return {0};
      });
  amrex::Long different = local;
  amrex::ParallelDescriptor::ReduceLongSum(different);
  return different;
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    auto const mesh = ReadTestMesh();
    for (int uncorrected_steps = 0; uncorrected_steps <= 1;
         ++uncorrected_steps) {
      lbm3d::LBM3D baseline(0.06, InitialCase(), mesh.geometry, mesh.layout);
      lbm3d::LBM3D corrected(0.06, InitialCase(), mesh.geometry, mesh.layout);
      baseline.InitData();
      corrected.InitData();
      for (int step = 0; step < uncorrected_steps; ++step) {
        baseline.AdvanceOneStep();
        corrected.AdvanceOneStep();
      }
      NoOpCorrection no_op(uncorrected_steps % 2 == 0);
      for (int step = 0; step < 4; ++step) {
        baseline.AdvanceOneStep();
        corrected.AdvanceOneStep(&no_op);
        AMREX_ALWAYS_ASSERT(CountDifferent(baseline.DistributionState(),
                                           corrected.DistributionState()) == 0);
      }
      AMREX_ALWAYS_ASSERT(no_op.Applied() == 4);
    }
  }
  amrex::Finalize();
}
