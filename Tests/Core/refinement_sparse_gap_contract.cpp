#include <CaseData.H>
#include <CoarseFineInterface.H>
#include <PhysicalPopulations.H>
#include <CompositeMetrics.H>
#include <D3Q19.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>

#include "RefinementFieldStream.H"

#include <AMReX.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <vector>

namespace {

constexpr int diagonal_direction = 7; // (1, 1, 0)
constexpr int source_x = 9;
constexpr int source_y = 8;
constexpr int source_z = 8;
constexpr int target_x = 11;
constexpr int target_y = 10;
constexpr int target_z = 8;
constexpr amrex::Real background_density = 1.125;
constexpr amrex::Real marked_density_increase = 0.04;

static_assert(lbm3d::d3q19::cx[diagonal_direction] == 1 &&
              lbm3d::d3q19::cy[diagonal_direction] == 1 &&
              lbm3d::d3q19::cz[diagonal_direction] == 0);

lbm3d::CaseDefinition MakeCase(bool marked, int fine_shift = 0) {
  lbm3d::CaseDefinition definition;
  definition.initial_condition =
      [marked, fine_shift](lbm3d::InitialStateWriter& writer) {
        writer.Fill([marked, fine_shift] AMREX_GPU_DEVICE(int i, int j,
                                                          int k) noexcept {
          amrex::Real const rho =
              background_density + (marked && i == source_x + fine_shift &&
                                            j == source_y && k == source_z
                                        ? marked_density_increase
                                        : 0.0);
          return lbm3d::MacroscopicState{rho, 0.0, 0.0, 0.0};
        });
      };
  return definition;
}

amrex::Real TargetPopulation(lbm3d::LBM3D const& fine, int fine_shift) {
  auto const& distribution = fine.DistributionState();
  auto const arrays = distribution.const_arrays();
  auto const reader = fine.MakePhysicalPopulationReader();
  amrex::Real value = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum>{}, amrex::TypeList<amrex::Real>{},
      distribution, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> amrex::GpuTuple<amrex::Real> {
        if (i == target_x + fine_shift && j == target_y && k == target_z) {
          return {reader.Read(arrays[box], i, j, k, diagonal_direction)};
        }
        return {0.0};
      });
  amrex::ParallelDescriptor::ReduceRealSum(value);
  return value;
}

struct Observation {
  amrex::Real half_step_target;
  amrex::Real full_step_target;
  amrex::Real mass_initial;
  amrex::Real mass_final;
};

Observation RunScenario(bool marked, int coarse_shift = 0) {
  int const fine_shift = 2 * coarse_shift;
  amrex::Box coarse_domain(amrex::IntVect(0), amrex::IntVect(15));
  coarse_domain.shift(0, coarse_shift);
  amrex::Box fine_domain = coarse_domain;
  fine_domain.refine(2);
  amrex::RealBox const physical_domain({0.0, 0.0, 0.0}, {16.0, 16.0, 16.0});
  amrex::Array<int, 3> const periodic{1, 1, 1};
  amrex::Geometry const coarse_geometry(coarse_domain, physical_domain, 0,
                                        periodic);
  amrex::Geometry const fine_geometry(fine_domain, physical_domain, 0,
                                      periodic);

  amrex::BoxArray coarse_boxes(coarse_domain);
  coarse_boxes.maxSize(8);
  amrex::BoxList covered_cells;
  covered_cells.push_back(
      amrex::Box(amrex::IntVect(4, 4, 4), amrex::IntVect(4, 4, 4)));
  covered_cells.push_back(
      amrex::Box(amrex::IntVect(5, 5, 4), amrex::IntVect(5, 5, 4)));
  amrex::BoxArray coarse_covered(covered_cells);
  coarse_covered.shift(0, coarse_shift);
  amrex::BoxArray fine_boxes = coarse_covered;
  fine_boxes.refine(2);
  amrex::IntVect const gap(10 + fine_shift, 9, 8);
  AMREX_ALWAYS_ASSERT(fine_boxes.numPts() == 16 &&
                      !fine_boxes[0].contains(gap) &&
                      !fine_boxes[1].contains(gap));

  lbm3d::GridLayout coarse_layout{
      coarse_boxes, amrex::DistributionMapping(coarse_boxes), true};
  lbm3d::GridLayout fine_layout{fine_boxes,
                                amrex::DistributionMapping(fine_boxes), false};
  lbm3d::LBM3D coarse(0.06, {}, MakeCase(false), coarse_geometry,
                      coarse_layout);
  lbm3d::LBM3D fine(0.06, {}, MakeCase(marked, fine_shift), fine_geometry,
                    fine_layout);
  coarse.InitData();
  fine.InitData();
  std::vector<lbm3d::LBM3D const*> const levels{&coarse, &fine};
  std::vector<amrex::BoxArray> const coverage{coarse_covered};
  amrex::Real const initial =
      lbm3d::ComputeCompositeMoments(levels, coverage).mass;

  lbm3d::CoarseFineInterface interface(coarse, fine, coarse_covered);
  interface.BeginCoarseStep();
  coarse.AdvanceOneStep();
  interface.SaveCoarseNew();
  fine.AdvanceOneStep();
  interface.FillFineHalfStep();
  amrex::Real const half_step_target = TargetPopulation(fine, fine_shift);
  fine.AdvanceOneStep();
  interface.FillFineFullStep();
  amrex::Real const full_step_target = TargetPopulation(fine, fine_shift);
  interface.RestrictFineToCoarse();
  amrex::Real const final =
      lbm3d::ComputeCompositeMoments(levels, coverage).mass;
  if (marked && coarse_shift == 0 &&
      std::getenv("LBM_REFINEMENT_FIELD_FIFO") != nullptr) {
    lbm3d::test::StreamCompositeField(coarse, fine);
  }
  return {half_step_target, full_step_target, initial, final};
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    auto const baseline = RunScenario(false);
    auto const marked = RunScenario(true);
    // Translate the marked fine source to x=-1 and the gap to x=0. The
    // parent of the source must be -1, including for half-time coverage.
    auto const shifted = RunScenario(true, -5);
    auto const shifted_drift =
        std::abs(shifted.mass_final - shifted.mass_initial) /
        shifted.mass_initial;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        shifted.half_step_target == marked.half_step_target &&
            shifted.full_step_target == marked.full_step_target &&
            shifted_drift < 1.e-6,
        "Translating a sparse gap across zero changed the transfer.");
    amrex::Real const half_difference =
        std::abs(marked.half_step_target - baseline.half_step_target);
    amrex::Real const full_increment =
        marked.full_step_target - baseline.full_step_target;
    amrex::Real const full_difference = std::abs(full_increment);
    amrex::Real const mass_drift =
        std::abs(marked.mass_final - marked.mass_initial) / marked.mass_initial;
    // The two fine islands cover only two parent cells. Their bounding box
    // also contains uncovered coarse cells, which must remain in the mass.
    amrex::Real const expected_background_mass =
        background_density * 16.0 * 16.0 * 16.0;
    amrex::Real const expected_marked_mass =
        expected_background_mass + marked_density_increase * 0.5 * 0.5 * 0.5;
    amrex::Print() << std::setprecision(17) << "SPARSE_GAP_CHECK ranks="
                   << amrex::ParallelDescriptor::NProcs()
                   << " half_difference=" << half_difference
                   << " full_difference=" << full_difference
                   << " mass_initial=" << marked.mass_initial
                   << " mass_final=" << marked.mass_final
                   << " mass_drift=" << mass_drift << '\n';
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::abs(baseline.mass_initial - expected_background_mass) < 2.e-5 &&
            std::abs(marked.mass_initial - expected_marked_mass) < 2.e-5,
        "Sparse composite mass must include coarse cells inside fine-level "
        "bounding-box gaps.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        half_difference < 1.e-8,
        "A one-cell virtual gap must not expose the first fine source at "
        "the half step.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        full_difference > 1.e-5,
        "The diagonal source must reach the second fine island at the full "
        "step.");
    // At rest the diagonal carries 1/36 of the density increment. The
    // virtual gap passes the first outgoing population without collision.
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::abs(full_increment - marked_density_increase / 36) < 1.e-8,
        "Sparse gap must preserve the signed diagonal density increment.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        mass_drift < 1.e-6,
        "Sparse diagonal transfer must conserve composite mass.");
    amrex::Print() << "SPARSE_GAP_PASS\n";
  }
  amrex::Finalize();
  return 0;
}
