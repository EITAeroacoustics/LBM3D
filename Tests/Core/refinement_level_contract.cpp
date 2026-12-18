#include <CasePackage.H>
#include <CoarseFineInterface.H>
#include <CompositeMetrics.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <PhysicalPopulations.H>

#include "RefinementFieldStream.H"
#include "RefinementPerturbation.H"

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_Gpu.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

lbm3d::CaseDefinition
MakeCaseDefinition(lbm3d::LoadedCasePackage const& package,
                   std::shared_ptr<amrex::MultiFab> initial_macros) {
  lbm3d::CaseDefinition definition;
  definition.boundary = package.boundary;
  definition.uniform_body_force = package.uniform_body_force;
  definition.initial_condition = [initial_macros = std::move(initial_macros)](
                                     lbm3d::InitialStateWriter& writer) {
    writer.FillFromMacroField(*initial_macros);
  };
  return definition;
}

amrex::Real IndependentCompositeMass(lbm3d::LBM3D const& coarse,
                                     lbm3d::LBM3D const& fine,
                                     amrex::Box const& coarse_region) {
  auto const& distribution = coarse.DistributionState();
  auto const arrays = distribution.const_arrays();
  auto const reader = coarse.MakePhysicalPopulationReader();
  amrex::Real covered_mass = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum>{}, amrex::TypeList<amrex::Real>{},
      distribution, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> amrex::GpuTuple<amrex::Real> {
        if (!coarse_region.contains(amrex::IntVect(AMREX_D_DECL(i, j, k)))) {
          return {0.0};
        }
        amrex::Real values[lbm3d::d3q19::ndir];
        reader.ReadCell(arrays[box], i, j, k, values);
        amrex::Real mass = 0.0;
        for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
          mass += values[q];
        }
        return {mass};
      });
  amrex::ParallelDescriptor::ReduceRealSum(covered_mass);
  amrex::Real coarse_volume = 1.0;
  for (int d = 0; d < 3; ++d) {
    coarse_volume *= coarse.DomainGeometry().CellSize(d);
  }
  return coarse.TotalMass() - coarse_volume * covered_mass + fine.TotalMass();
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    std::string directory;
    amrex::ParmParse("package").get("path", directory);
    auto const package = lbm3d::ReadCasePackage(directory);
    AMREX_ALWAYS_ASSERT(package.refined_levels.size() == 1);
    std::string invalid_geometry;
    amrex::ParmParse("test").query("invalid_geometry", invalid_geometry);
    if (!invalid_geometry.empty()) {
      auto const parent = lbm3d::CaseGeometry(package);
      auto const fine = lbm3d::LevelGeometry(package, 1);
      auto fine_domain = fine.Domain();
      auto prob_lo = package.prob_lo;
      amrex::Array<int, 3> periodic{};
      for (int axis = 0; axis < 3; ++axis) {
        periodic[axis] = fine.isPeriodic(axis);
      }
      if (invalid_geometry == "index") {
        fine_domain.shift(0, 1);
      } else if (invalid_geometry == "bounds") {
        prob_lo[0] += 0.5 * fine.CellSize(0);
      } else {
        amrex::Abort("Unknown refinement geometry test probe.");
      }
      amrex::Geometry const invalid_fine(
          fine_domain, amrex::RealBox(prob_lo, package.prob_hi), 0, periodic);
      lbm3d::CoarseFineInterface::ValidateGeometry(parent, invalid_fine);
      amrex::Abort("Invalid refinement geometry was accepted.");
    }
    auto const& fine_level = package.refined_levels.front();
    bool uniform = true;
    amrex::ParmParse("test").query("uniform", uniform);
    std::string perturbation = "none";
    amrex::ParmParse("test").query("perturbation", perturbation);
    int steps = 10;
    amrex::ParmParse("test").query("steps", steps);
    bool require_conservation = true;
    amrex::ParmParse("test").query("require_conservation",
                                   require_conservation);
    bool stream_field = false;
    amrex::ParmParse("test").query("stream_field", stream_field);
    bool stream_macro = false;
    amrex::ParmParse("test").query("stream_macro", stream_macro);
    bool print_step_metrics = false;
    amrex::ParmParse("test").query("print_step_metrics", print_step_metrics);
    bool measure_timing = false;
    amrex::ParmParse("test").query("measure_timing", measure_timing);
    bool reject_missing_snapshot = false;
    amrex::ParmParse("test").query("reject_missing_snapshot",
                                   reject_missing_snapshot);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !measure_timing || steps == 60,
        "Refinement timing requires 10 warmup and 50 measured coarse steps.");
    amrex::Real mass_tolerance = 1.e-8;
    amrex::Real momentum_tolerance = 1.e-8;
    amrex::ParmParse("test").query("mass_tolerance", mass_tolerance);
    amrex::ParmParse("test").query("momentum_tolerance", momentum_tolerance);
    amrex::Real nu = 0.06;
    amrex::ParmParse("physics").query("nu", nu);
    lbm3d::GridLayout coarse_layout{package.boxes,
                                    amrex::DistributionMapping(package.boxes)};
    lbm3d::GridLayout fine_layout{
        fine_level.boxes, amrex::DistributionMapping(fine_level.boxes), false};
    auto coarse_macros = std::make_shared<amrex::MultiFab>(
        coarse_layout.boxes, coarse_layout.mapping, 4, 0,
        amrex::MFInfo().SetArena(amrex::The_Cpu_Arena()));
    auto fine_macros = std::make_shared<amrex::MultiFab>(
        fine_layout.boxes, fine_layout.mapping, 4, 0,
        amrex::MFInfo().SetArena(amrex::The_Cpu_Arena()));
    lbm3d::ReadInitialMacros(directory, *coarse_macros);
    lbm3d::ReadLevelInitialMacros(directory, 1, *fine_macros);
    lbm3d::test::AddInterfacePerturbation(
        *coarse_macros, lbm3d::CaseGeometry(package), fine_level.coarse_region,
        lbm3d::CaseGeometry(package).CellSize(0), perturbation);
    lbm3d::test::AddInterfacePerturbation(
        *fine_macros, lbm3d::LevelGeometry(package, 1),
        fine_level.coarse_region, lbm3d::CaseGeometry(package).CellSize(0),
        perturbation);
    lbm3d::LBM3D coarse(nu, {}, MakeCaseDefinition(package, coarse_macros),
                        lbm3d::CaseGeometry(package), coarse_layout);
    lbm3d::LBM3D fine(nu, {}, MakeCaseDefinition(package, fine_macros),
                      lbm3d::LevelGeometry(package, 1), fine_layout);
    coarse.InitData();
    fine.InitData();
    amrex::Real const coarse_mass = coarse.TotalMass();
    amrex::Real const fine_mass = fine.TotalMass();
    auto const coarse_cell_size = coarse.DomainGeometry().CellSizeArray();
    auto const fine_cell_size = fine.DomainGeometry().CellSizeArray();
    amrex::Real const coarse_cell_volume =
        coarse_cell_size[0] * coarse_cell_size[1] * coarse_cell_size[2];
    amrex::Real const fine_cell_volume =
        fine_cell_size[0] * fine_cell_size[1] * fine_cell_size[2];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        fine.TimeStep() == coarse.TimeStep() / 2.0 &&
            std::abs((fine.RelaxationTime() - 0.5) /
                         (coarse.RelaxationTime() - 0.5) -
                     2.0) < 1.e-13,
        "Independent coarse and fine AA level initialization failed.");
    if (uniform && perturbation == "none") {
      amrex::Real const expected_coarse_mass =
          1.125 * package.boxes.numPts() * coarse_cell_volume;
      amrex::Real const expected_fine_mass =
          1.125 * fine_level.boxes.numPts() * fine_cell_volume;
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          std::abs(coarse_mass / expected_coarse_mass - 1.0) < 1.e-7 &&
              std::abs(fine_mass / expected_fine_mass - 1.0) < 1.e-7,
          "Uniform coarse and fine fields did not initialize correctly.");
    }
    lbm3d::CoarseFineInterface interface(
        coarse, fine, amrex::BoxArray(fine_level.coarse_region));
    if (reject_missing_snapshot) {
      interface.BeginCoarseStep();
      coarse.AdvanceOneStep();
      fine.AdvanceOneStep();
      interface.FillFineHalfStep();
      amrex::Abort("FillFineHalfStep accepted a missing coarse snapshot.");
    }
    std::vector<lbm3d::LBM3D const*> const levels{&coarse, &fine};
    std::vector<amrex::BoxArray> const covered_regions{
        amrex::BoxArray(fine_level.coarse_region)};
    auto const composite_initial =
        lbm3d::ComputeCompositeMoments(levels, covered_regions);
    amrex::Real const independent_initial =
        IndependentCompositeMass(coarse, fine, fine_level.coarse_region);
    auto previous = composite_initial;
    amrex::Real max_step_mass_drift = 0.0;
    amrex::Real max_total_mass_drift = 0.0;
    amrex::Real max_total_momentum_drift = 0.0;
    amrex::Real timing_start = 0.0;
    amrex::Real measured_seconds = 0.0;
    for (int coarse_step = 0; coarse_step < steps; ++coarse_step) {
      if (measure_timing && coarse_step == 10) {
        amrex::Gpu::streamSynchronizeAll();
        timing_start = amrex::second();
      }
      interface.BeginCoarseStep();
      coarse.AdvanceOneStep();
      interface.SaveCoarseNew();
      fine.AdvanceOneStep();
      interface.FillFineHalfStep();
      fine.AdvanceOneStep();
      interface.FillFineFullStep();
      interface.RestrictFineToCoarse();
      if (measure_timing && coarse_step == 59) {
        amrex::Gpu::streamSynchronizeAll();
        measured_seconds = amrex::second() - timing_start;
      }
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          coarse.Step() == coarse_step + 1 &&
              fine.Step() == 2 * (coarse_step + 1) &&
              std::abs(coarse.Time() - fine.Time()) <
                  1.e-12 * std::max(1.0, coarse.Time()),
          "Coarse/fine steps and physical time must synchronize after every "
          "coarse step.");
      if (measure_timing) {
        continue;
      }
      auto const current =
          lbm3d::ComputeCompositeMoments(levels, covered_regions);
      max_step_mass_drift =
          std::max(max_step_mass_drift, std::abs(current.mass - previous.mass) /
                                            composite_initial.mass);
      max_total_mass_drift =
          std::max(max_total_mass_drift,
                   std::abs(current.mass - composite_initial.mass) /
                       composite_initial.mass);
      for (int d = 0; d < 3; ++d) {
        max_total_momentum_drift = std::max(
            max_total_momentum_drift,
            std::abs(current.momentum[d] - composite_initial.momentum[d]) /
                composite_initial.mass);
      }
      if (print_step_metrics) {
        amrex::Print() << std::setprecision(17)
                       << "REFINEMENT_STEP step=" << coarse.Step()
                       << " composite_mass=" << current.mass
                       << " composite_kinetic=" << current.kinetic_energy
                       << " composite_momentum_x=" << current.momentum[0]
                       << " composite_momentum_y=" << current.momentum[1]
                       << " composite_momentum_z=" << current.momentum[2]
                       << '\n';
      }
      previous = current;
    }
    if (measure_timing) {
      previous = lbm3d::ComputeCompositeMoments(levels, covered_regions);
      max_step_mass_drift = -1.0;
      max_total_mass_drift = std::abs(previous.mass - composite_initial.mass) /
                             composite_initial.mass;
      for (int d = 0; d < 3; ++d) {
        max_total_momentum_drift = std::max(
            max_total_momentum_drift,
            std::abs(previous.momentum[d] - composite_initial.momentum[d]) /
                composite_initial.mass);
      }
      amrex::ParallelDescriptor::ReduceRealMax(measured_seconds);
      amrex::Print() << std::setprecision(17)
                     << "REFINEMENT_TIMING warmup=10 measured=50 seconds="
                     << measured_seconds
                     << " seconds_per_coarse_step=" << measured_seconds / 50.0
                     << '\n';
    }
    amrex::Real const independent_final =
        IndependentCompositeMass(coarse, fine, fine_level.coarse_region);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::abs(coarse.Time() - fine.Time()) <
                1.e-12 * std::max(1.0, coarse.Time()) &&
            coarse.Step() == steps && fine.Step() == 2 * steps &&
            (!(uniform && perturbation == "none") ||
             std::abs(fine.TotalMass() / fine_mass - 1.0) < 1.e-7),
        "Fixed two-level AA subcycling failed the uniform-flow check.");
    if (stream_field) {
      lbm3d::test::StreamCompositeField(coarse, fine);
    }
    if (stream_macro) {
      lbm3d::test::StreamMacroscopicFields(coarse, &fine);
    }
    amrex::Print()
        << std::setprecision(17)
        << (require_conservation ? "REFINEMENT_LEVEL_CHECK ranks="
                                 : "REFINEMENT_LEVEL_DIAGNOSTIC ranks=")
        << amrex::ParallelDescriptor::NProcs()
        << " coarse_dt=" << coarse.TimeStep() << " fine_dt=" << fine.TimeStep()
        << " coarse_mass=" << coarse_mass << " fine_mass=" << fine_mass
        << " composite_mass_drift="
        << (previous.mass - composite_initial.mass) / composite_initial.mass
        << " composite_mass_initial=" << composite_initial.mass
        << " composite_mass_final=" << previous.mass
        << " independent_mass_initial=" << independent_initial
        << " independent_mass_final=" << independent_final
        << " independent_mass_drift="
        << (independent_final - independent_initial) / independent_initial
        << " composite_kinetic_initial=" << composite_initial.kinetic_energy
        << " composite_kinetic_final=" << previous.kinetic_energy
        << " composite_momentum_final=" << previous.momentum[0] << ','
        << previous.momentum[1] << ',' << previous.momentum[2]
        << " max_step_mass_drift=" << max_step_mass_drift
        << " max_total_mass_drift=" << max_total_mass_drift
        << " max_total_momentum_drift=" << max_total_momentum_drift << '\n';
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::abs(independent_initial - composite_initial.mass) <
                1.e-10 * composite_initial.mass &&
            std::abs(independent_final - previous.mass) <
                1.e-10 * composite_initial.mass,
        "Composite mass reduction disagrees with independent covered-cell "
        "subtraction.");
    if (require_conservation) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          max_total_mass_drift <= mass_tolerance &&
              max_total_momentum_drift <= momentum_tolerance,
          "Refined composite mass or momentum drift exceeded tolerance.");
      amrex::Print() << "REFINEMENT_LEVEL_PASS\n";
    }
  }
  amrex::Finalize();
  return 0;
}
