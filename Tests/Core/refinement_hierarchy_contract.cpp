#include <CasePackage.H>
#include <CompositeMetrics.H>
#include <FixedHierarchyDriver.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>

#include "RefinementFieldStream.H"
#include "RefinementPerturbation.H"

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_Gpu.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

lbm3d::CaseDefinition
MakeCaseDefinition(lbm3d::LoadedCasePackage const& package,
                   std::shared_ptr<amrex::MultiFab> macros) {
  lbm3d::CaseDefinition definition;
  definition.boundary = package.boundary;
  definition.uniform_body_force = package.uniform_body_force;
  definition.initial_condition =
      [macros = std::move(macros)](lbm3d::InitialStateWriter& writer) {
        writer.FillFromMacroField(*macros);
      };
  return definition;
}

lbm3d::CompositeMoments
InitialMoments(std::vector<std::shared_ptr<amrex::MultiFab>> const& macros,
               std::vector<amrex::Geometry> const& geometries,
               std::vector<amrex::Box> const& covered_regions) {
  std::array<amrex::Real, 5> totals{};
  for (std::size_t level = 0; level < macros.size(); ++level) {
    amrex::Real volume = 1.0;
    for (int d = 0; d < 3; ++d) {
      volume *= geometries[level].CellSize(d);
    }
    for (amrex::MFIter mfi(*macros[level], false); mfi.isValid(); ++mfi) {
      auto const values = macros[level]->const_array(mfi);
      for (amrex::BoxIterator cell(mfi.validbox()); cell.ok(); ++cell) {
        auto const& index = cell();
        if (level < covered_regions.size() &&
            covered_regions[level].contains(index)) {
          continue;
        }
        amrex::Real const rho = values(index, 0);
        totals[0] += rho * volume;
        amrex::Real velocity_squared = 0.0;
        for (int d = 0; d < 3; ++d) {
          amrex::Real const velocity = values(index, d + 1);
          totals[d + 1] += rho * velocity * volume;
          velocity_squared += velocity * velocity;
        }
        totals[4] += 0.5 * rho * velocity_squared * volume;
      }
    }
  }
  for (auto& value : totals) {
    amrex::ParallelDescriptor::ReduceRealSum(value);
  }
  return {totals[0], {totals[1], totals[2], totals[3]}, totals[4]};
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    std::string directory;
    amrex::ParmParse("package").get("path", directory);
    auto const package = lbm3d::ReadCasePackage(directory);
    int const level_count = lbm3d::LevelCount(package);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        level_count >= 4, "Hierarchy contract requires four levels.");
    int steps = 10;
    amrex::ParmParse("test").query("steps", steps);
    AMREX_ALWAYS_ASSERT(steps >= 0);
    std::string perturbation = "none";
    amrex::ParmParse("test").query("perturbation", perturbation);
    int interface_level = 1;
    amrex::ParmParse("test").query("interface_level", interface_level);
    AMREX_ALWAYS_ASSERT(interface_level > 0 && interface_level < level_count);
    bool stream_field = false;
    bool stream_macro = false;
    bool measure_timing = false;
    bool reject_partial_base = false;
    bool reject_refined_force = false;
    bool reject_child_guard = false;
    std::string reject_geometry;
    amrex::ParmParse("test").query("stream_field", stream_field);
    amrex::ParmParse("test").query("stream_macro", stream_macro);
    amrex::ParmParse("test").query("measure_timing", measure_timing);
    amrex::ParmParse("test").query("reject_partial_base", reject_partial_base);
    amrex::ParmParse("test").query("reject_refined_force",
                                   reject_refined_force);
    amrex::ParmParse("test").query("reject_child_guard", reject_child_guard);
    amrex::ParmParse("test").query("reject_geometry", reject_geometry);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !measure_timing || steps == 60,
        "Hierarchy timing requires 10 warmup and 50 measured coarse steps.");
    amrex::Real mass_tolerance = 1.e-8;
    amrex::Real momentum_tolerance = 1.e-8;
    amrex::ParmParse("test").query("mass_tolerance", mass_tolerance);
    amrex::ParmParse("test").query("momentum_tolerance", momentum_tolerance);
    amrex::Real nu = 0.06;
    amrex::ParmParse("physics").query("nu", nu);
    lbm3d::SolverParameters parameters(nu);
    parameters.max_step = steps;

    std::vector<std::shared_ptr<amrex::MultiFab>> macros;
    std::vector<lbm3d::CaseDefinition> definitions;
    std::vector<amrex::Geometry> geometries;
    std::vector<lbm3d::GridLayout> layouts;
    std::vector<amrex::Box> covered_regions;
    macros.reserve(level_count);
    definitions.reserve(level_count);
    geometries.reserve(level_count);
    layouts.reserve(level_count);
    covered_regions.reserve(level_count - 1);
    for (int level = 0; level < level_count; ++level) {
      lbm3d::GridLayout layout{lbm3d::LevelBoxes(package, level),
                               lbm3d::SelectLevelMapping(package, level)};
      auto field = std::make_shared<amrex::MultiFab>(
          layout.boxes, layout.mapping, 4, 0,
          amrex::MFInfo().SetArena(amrex::The_Cpu_Arena()));
      lbm3d::ReadLevelInitialMacros(directory, level, *field);
      geometries.push_back(lbm3d::LevelGeometry(package, level));
      if (level > 0) {
        covered_regions.push_back(
            package.refined_levels[level - 1].coarse_region);
      }
      macros.push_back(field);
      definitions.push_back(MakeCaseDefinition(package, field));
      layouts.push_back(std::move(layout));
    }
    if (perturbation != "none") {
      auto const& region = covered_regions[interface_level - 1];
      amrex::Real const coarse_width =
          geometries[interface_level - 1].CellSize(0);
      for (int level = 0; level < level_count; ++level) {
        lbm3d::test::AddInterfacePerturbation(*macros[level], geometries[level],
                                              region, coarse_width,
                                              perturbation);
      }
    }
    auto const initial = InitialMoments(macros, geometries, covered_regions);
    if (reject_partial_base) {
      amrex::Box partial = layouts.front().boxes.minimalBox();
      partial.setBig(0, partial.smallEnd(0) + partial.length(0) / 2 - 1);
      amrex::BoxArray partial_boxes(partial);
      layouts.front() = {partial_boxes,
                         amrex::DistributionMapping(partial_boxes), false};
    }
    if (reject_refined_force) {
      definitions[1].uniform_body_force.x = 0.001;
    }
    if (reject_child_guard) {
      auto& child_boxes = layouts[1].boxes;
      int const shift = geometries[1].Domain().smallEnd(0) -
                        child_boxes.minimalBox().smallEnd(0);
      child_boxes.shift(0, shift);
    }
    if (!reject_geometry.empty()) {
      auto fine_domain = geometries[1].Domain();
      auto prob_lo = package.prob_lo;
      amrex::Array<int, 3> periodic{};
      for (int axis = 0; axis < 3; ++axis) {
        periodic[axis] = geometries[1].isPeriodic(axis);
      }
      if (reject_geometry == "index") {
        fine_domain.shift(0, 1);
      } else if (reject_geometry == "bounds") {
        prob_lo[0] += 0.5 * geometries[1].CellSize(0);
      } else {
        amrex::Abort("Unknown hierarchy geometry test probe.");
      }
      geometries[1] = amrex::Geometry(
          fine_domain, amrex::RealBox(prob_lo, package.prob_hi), 0, periodic);
    }
    lbm3d::FixedHierarchyDriver driver(parameters, std::move(definitions),
                                       std::move(geometries),
                                       std::move(layouts));
    std::vector<lbm3d::LBM3D const*> solvers;
    solvers.reserve(level_count);
    for (int level = 0; level < level_count; ++level) {
      solvers.push_back(&driver.Level(level));
    }
    amrex::Real max_mass_drift = 0.0;
    amrex::Real max_momentum_drift = 0.0;
    amrex::Real timing_start = 0.0;
    amrex::Real measured_seconds = 0.0;
    driver.Run([&](lbm3d::FixedHierarchyDriver const& current_driver) {
      int const step = current_driver.Level(0).Step();
      if (measure_timing) {
        if (step == 10) {
          amrex::Gpu::streamSynchronizeAll();
          timing_start = amrex::second();
        } else if (step == 60) {
          amrex::Gpu::streamSynchronizeAll();
          measured_seconds = amrex::second() - timing_start;
        }
        return;
      }
      auto const current =
          lbm3d::ComputeCompositeMoments(solvers, driver.CoveredRegions());
      max_mass_drift = std::max(
          max_mass_drift, std::abs(current.mass - initial.mass) / initial.mass);
      for (int d = 0; d < 3; ++d) {
        max_momentum_drift = std::max(
            max_momentum_drift,
            std::abs(current.momentum[d] - initial.momentum[d]) / initial.mass);
      }
    });
    for (int level = 0; level < level_count; ++level) {
      int const factor = 1 << level;
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          driver.Level(level).Step() == factor * steps &&
              std::abs(driver.Level(level).Time() - driver.Level(0).Time()) <
                  1.e-12 * std::max(1.0, driver.Level(0).Time()),
          "Hierarchy subcycling must synchronize every level in physical "
          "time and step count.");
    }
    auto const final =
        lbm3d::ComputeCompositeMoments(solvers, driver.CoveredRegions());
    max_mass_drift = std::max(
        max_mass_drift, std::abs(final.mass - initial.mass) / initial.mass);
    for (int d = 0; d < 3; ++d) {
      max_momentum_drift = std::max(
          max_momentum_drift,
          std::abs(final.momentum[d] - initial.momentum[d]) / initial.mass);
    }
    if (measure_timing) {
      amrex::ParallelDescriptor::ReduceRealMax(measured_seconds);
      amrex::Print() << std::setprecision(17)
                     << "HIERARCHY_TIMING warmup=10 measured=50 seconds="
                     << measured_seconds
                     << " seconds_per_coarse_step=" << measured_seconds / 50.0
                     << '\n';
    }
    if (stream_field) {
      lbm3d::test::StreamHierarchyField(solvers);
    }
    if (stream_macro) {
      lbm3d::test::StreamHierarchyMacros(solvers);
    }
    amrex::Print() << std::setprecision(17) << "HIERARCHY_LEVEL_CHECK ranks="
                   << amrex::ParallelDescriptor::NProcs()
                   << " levels=" << level_count << " step=" << steps
                   << " time=" << driver.Level(0).Time()
                   << " mass_initial=" << initial.mass
                   << " mass_final=" << final.mass
                   << " momentum_initial=" << initial.momentum[0] << ','
                   << initial.momentum[1] << ',' << initial.momentum[2]
                   << " momentum_final=" << final.momentum[0] << ','
                   << final.momentum[1] << ',' << final.momentum[2]
                   << " kinetic_final=" << final.kinetic_energy
                   << " max_mass_drift=" << max_mass_drift
                   << " max_momentum_drift=" << max_momentum_drift << '\n';
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        max_mass_drift <= mass_tolerance &&
            max_momentum_drift <= momentum_tolerance,
        "Hierarchy composite mass or momentum drift exceeded tolerance.");
    amrex::Print() << "HIERARCHY_LEVEL_PASS\n";
  }
  amrex::Finalize();
  return 0;
}
