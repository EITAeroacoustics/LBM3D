#include <CasePackage.H>
#include <PhysicalPopulations.H>
#include <CompositeMetrics.H>
#include <FixedHierarchyDriver.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <CompositeFluidVolumeCorrection.H>
#include <D3Q19.H>
#include <PopulationStepCorrection.H>
#include <ReflectedTransportCorrection.H>
#include <SurfelData.H>
#include <Collision.H>
#include <EquilibriumSponge.H>
#include <LegacySpongeProfile.H>

#include "../Core/RefinementFieldStream.H"

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using Four = std::array<double, 4>;

struct StepLedger {
  Four previous_fluid{};
  Four previous_outgoing{};
  Four previous_sponge_change{};
};

struct SpongeFixture {
  lbm3d::LegacySpongeProfile profile;
  lbm3d::EquilibriumSponge source;
};

SpongeFixture MakeSponge(lbm3d::LBM3D const& coarse,
                         lbm3d::BoundaryConditions const& boundary,
                         lbm3d::SpongeStrengths strengths) {
  SpongeFixture sponge;
  auto const domain = coarse.DomainGeometry().Domain();
  sponge.profile.lo_x = domain.smallEnd(0);
  sponge.profile.hi_x = domain.bigEnd(0);
  sponge.profile.inlet_width = boundary.inlet_sponge_width_cells;
  sponge.profile.outlet_width = boundary.outlet_sponge_width_cells;
  sponge.profile.inlet_strength = strengths.inlet;
  sponge.profile.outlet_strength = strengths.outlet;
  sponge.source.reference_density = boundary.outlet_density;
  sponge.source.reference_ux = boundary.inlet_velocity[0];
  sponge.source.reference_uy = boundary.inlet_velocity[1];
  sponge.source.reference_uz = boundary.inlet_velocity[2];
  return sponge;
}

Four FluidTotals(
    lbm3d::FixedHierarchyDriver const& driver,
    lbm3d::ibm::CompositeFluidVolumeCorrection& volume_correction) {
  std::vector<lbm3d::LBM3D const*> levels;
  std::vector<lbm3d::PhysicalPopulationReader> readers;
  levels.reserve(driver.LevelCount());
  readers.reserve(driver.LevelCount());
  for (int level = 0; level < driver.LevelCount(); ++level) {
    levels.push_back(&driver.Level(level));
    readers.push_back(driver.Level(level).MakePhysicalPopulationReader());
  }
  auto const all =
      lbm3d::ComputeCompositeMoments(levels, driver.CoveredRegions());
  double const missing_mass = volume_correction.MissingFluidMass(readers);
  auto const missing_momentum = volume_correction.MissingFluidMomentum(readers);
  return {all.mass - missing_mass, all.momentum[0] - missing_momentum[0],
          all.momentum[1] - missing_momentum[1],
          all.momentum[2] - missing_momentum[2]};
}

Four OutgoingBoundaryFlux(lbm3d::LBM3D const& coarse,
                          lbm3d::BoundaryConditions const& boundary,
                          lbm3d::SpongeStrengths strengths) {
  if (boundary.lo[0] != lbm3d::BoundaryCondition::VelocityInlet) {
    return {};
  }
  auto const& distribution = coarse.DistributionState();
  auto const fields = distribution.const_arrays();
  auto const reader = coarse.MakePhysicalPopulationReader();
  auto const& geometry = coarse.DomainGeometry();
  int const lo_x = geometry.Domain().smallEnd(0);
  int const hi_x = geometry.Domain().bigEnd(0);
  amrex::Real const tau = coarse.RelaxationTime();
  auto const sponge = MakeSponge(coarse, boundary, strengths);
  amrex::GpuArray<amrex::Real, lbm3d::d3q19::ndir> weights{};
  amrex::GpuArray<int, lbm3d::d3q19::ndir> cx{};
  amrex::GpuArray<int, lbm3d::d3q19::ndir> cy{};
  amrex::GpuArray<int, lbm3d::d3q19::ndir> cz{};
  for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
    weights[q] = amrex::Real(lbm3d::d3q19::weight_numerators[q]) /
                 lbm3d::d3q19::weight_denominator;
    cx[q] = lbm3d::d3q19::cx[q];
    cy[q] = lbm3d::d3q19::cy[q];
    cz[q] = lbm3d::d3q19::cz[q];
  }
  auto const reduced = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum,
                      amrex::ReduceOpSum, amrex::ReduceOpSum>{},
      amrex::TypeList<amrex::Real, amrex::Real, amrex::Real, amrex::Real>{},
      distribution, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
          -> amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Real,
                             amrex::Real> {
        if (i != lo_x && i != hi_x) {
          return {0.0, 0.0, 0.0, 0.0};
        }
        amrex::Real incoming[lbm3d::d3q19::ndir];
        reader.ReadCell(fields[box], i, j, k, incoming);
        auto moments = lbm3d::ComputeMoments(incoming, cx, cy, cz);
        amrex::Real const strength = sponge.profile.Strength(i);
        if (strength != 0.0) {
          moments = sponge.source.CorrectedMoments(moments, strength);
        }
        amrex::Real outgoing[4]{};
        int const normal = i == lo_x ? -1 : 1;
        for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
          if (cx[q] * normal > 0) {
            amrex::Real post = lbm3d::PostCollisionPopulation<false>(
                incoming[q], weights[q], cx[q], cy[q], cz[q], moments, tau,
                amrex::GpuArray<amrex::Real, 3>{});
            if (strength != 0.0) {
              post += sponge.source.SourcePopulation(weights[q], cx[q], cy[q],
                                                     cz[q], moments, strength);
            }
            outgoing[0] += post;
            outgoing[1] += cx[q] * post;
            outgoing[2] += cy[q] * post;
            outgoing[3] += cz[q] * post;
          }
        }
        return {outgoing[0], outgoing[1], outgoing[2], outgoing[3]};
      });
  Four outgoing{amrex::get<0>(reduced), amrex::get<1>(reduced),
                amrex::get<2>(reduced), amrex::get<3>(reduced)};
  double cell_volume = 1.0;
  for (int axis = 0; axis < 3; ++axis) {
    cell_volume *= geometry.CellSize(axis);
  }
  for (int component = 0; component < 4; ++component) {
    outgoing[component] *= cell_volume;
    amrex::ParallelDescriptor::ReduceRealSum(outgoing[component]);
  }
  return outgoing;
}

Four SpongeNetChange(lbm3d::LBM3D const& coarse,
                     lbm3d::BoundaryConditions const& boundary,
                     lbm3d::SpongeStrengths strengths) {
  if (boundary.lo[0] != lbm3d::BoundaryCondition::VelocityInlet) {
    return {};
  }
  auto const& distribution = coarse.DistributionState();
  auto const fields = distribution.const_arrays();
  auto const reader = coarse.MakePhysicalPopulationReader();
  auto const sponge = MakeSponge(coarse, boundary, strengths);
  // Type II changes conserved moments through both BGK(feq*) and its source.
  amrex::Real const collision_factor = 1.0 + 0.5 / coarse.RelaxationTime();
  auto const reduced = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum,
                      amrex::ReduceOpSum, amrex::ReduceOpSum>{},
      amrex::TypeList<amrex::Real, amrex::Real, amrex::Real, amrex::Real>{},
      distribution, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
          -> amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Real,
                             amrex::Real> {
        amrex::Real const strength = sponge.profile.Strength(i);
        if (strength == 0.0) {
          return {0.0, 0.0, 0.0, 0.0};
        }
        auto const raw = reader.ReadMoments(fields[box], i, j, k);
        auto const corrected = sponge.source.CorrectedMoments(raw, strength);
        amrex::Real const net_strength = strength * collision_factor;
        return {
            net_strength * (sponge.source.reference_density - corrected.rho),
            net_strength *
                (sponge.source.reference_density * sponge.source.reference_ux -
                 corrected.rho * corrected.ux),
            net_strength *
                (sponge.source.reference_density * sponge.source.reference_uy -
                 corrected.rho * corrected.uy),
            net_strength *
                (sponge.source.reference_density * sponge.source.reference_uz -
                 corrected.rho * corrected.uz)};
      });
  Four source{amrex::get<0>(reduced), amrex::get<1>(reduced),
              amrex::get<2>(reduced), amrex::get<3>(reduced)};
  double cell_volume = 1.0;
  for (int axis = 0; axis < 3; ++axis) {
    cell_volume *= coarse.DomainGeometry().CellSize(axis);
  }
  for (double& component : source) {
    component *= cell_volume;
    amrex::ParallelDescriptor::ReduceRealSum(component);
  }
  return source;
}

Four Incoming(lbm3d::LBM3D const& coarse,
              lbm3d::BoundaryConditions const& boundary) {
  if (boundary.lo[0] != lbm3d::BoundaryCondition::VelocityInlet) {
    return {};
  }
  auto const& distribution = coarse.DistributionState();
  auto const fields = distribution.const_arrays();
  auto const reader = coarse.MakePhysicalPopulationReader();
  auto const& geometry = coarse.DomainGeometry();
  int const lo_x = geometry.Domain().smallEnd(0);
  int const hi_x = geometry.Domain().bigEnd(0);
  amrex::GpuArray<int, lbm3d::d3q19::ndir> cx{};
  amrex::GpuArray<int, lbm3d::d3q19::ndir> cy{};
  amrex::GpuArray<int, lbm3d::d3q19::ndir> cz{};
  for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
    cx[q] = lbm3d::d3q19::cx[q];
    cy[q] = lbm3d::d3q19::cy[q];
    cz[q] = lbm3d::d3q19::cz[q];
  }
  auto const reduced = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum,
                      amrex::ReduceOpSum, amrex::ReduceOpSum>{},
      amrex::TypeList<amrex::Real, amrex::Real, amrex::Real, amrex::Real>{},
      distribution, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
          -> amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Real,
                             amrex::Real> {
        if (i != lo_x && i != hi_x) {
          return {0.0, 0.0, 0.0, 0.0};
        }
        int const normal = i == lo_x ? -1 : 1;
        amrex::Real incoming[4]{};
        for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
          if (cx[q] * normal < 0) {
            amrex::Real const value = reader.Read(fields[box], i, j, k, q);
            incoming[0] += value;
            incoming[1] += cx[q] * value;
            incoming[2] += cy[q] * value;
            incoming[3] += cz[q] * value;
          }
        }
        return {incoming[0], incoming[1], incoming[2], incoming[3]};
      });
  Four incoming{amrex::get<0>(reduced), amrex::get<1>(reduced),
                amrex::get<2>(reduced), amrex::get<3>(reduced)};
  double cell_volume = 1.0;
  for (int axis = 0; axis < 3; ++axis) {
    cell_volume *= geometry.CellSize(axis);
  }
  for (double& component : incoming) {
    component *= cell_volume;
    amrex::ParallelDescriptor::ReduceRealSum(component);
  }
  return incoming;
}

lbm3d::CaseDefinition
MakeCaseDefinition(lbm3d::LoadedCasePackage const& package,
                   std::string const& directory, int level,
                   lbm3d::GridLayout const& layout) {
  lbm3d::CaseDefinition definition;
  definition.boundary = package.boundary;
  if (level > 0) {
    definition.boundary.inlet_sponge_width_cells = 0;
    definition.boundary.outlet_sponge_width_cells = 0;
  }
  definition.uniform_body_force = package.uniform_body_force;
  definition.initial_condition = [directory, level, boxes = layout.boxes,
                                  mapping = layout.mapping](
                                     lbm3d::InitialStateWriter& writer) {
    amrex::MultiFab macros(boxes, mapping, 4, 0,
                           amrex::MFInfo().SetArena(amrex::The_Cpu_Arena()));
    lbm3d::ReadLevelInitialMacros(directory, level, macros);
    writer.FillFromMacroField(macros);
  };
  return definition;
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
        level_count >= 4 && level_count <= 6,
        "Refined Surfel contract requires four to six levels.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !package.has_surfels || package.surfel_level == level_count - 1,
        "Refined Surfel contract requires Surfels on the finest level.");

    int steps = 10;
    amrex::ParmParse("test").query("steps", steps);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(steps >= 0,
                                     "test.steps must be nonnegative.");
    bool collect_loads = true;
    amrex::ParmParse("test").query("collect_loads", collect_loads);
    bool const ledger_supported =
        package.sponge_layout.boxes.empty() &&
        package.boundary.lo[1] == lbm3d::BoundaryCondition::Periodic &&
        package.boundary.hi[1] == lbm3d::BoundaryCondition::Periodic &&
        package.boundary.lo[2] == lbm3d::BoundaryCondition::Periodic &&
        package.boundary.hi[2] == lbm3d::BoundaryCondition::Periodic;
    amrex::Real nu = 0.1;
    amrex::ParmParse("physics").query("nu", nu);
    lbm3d::SolverParameters parameters(nu);
    parameters.max_step = steps;

    std::vector<lbm3d::CaseDefinition> definitions;
    std::vector<amrex::Geometry> geometries;
    std::vector<lbm3d::GridLayout> layouts;
    definitions.reserve(level_count);
    geometries.reserve(level_count);
    layouts.reserve(level_count);
    for (int level = 0; level < level_count; ++level) {
      lbm3d::GridLayout layout{lbm3d::LevelBoxes(package, level),
                               lbm3d::SelectLevelMapping(package, level)};
      definitions.push_back(
          MakeCaseDefinition(package, directory, level, layout));
      geometries.push_back(lbm3d::LevelGeometry(package, level));
      layouts.push_back(std::move(layout));
    }

    std::unique_ptr<lbm3d::ibm::ReflectedTransportCorrection>
        reflected_correction;
    if (package.has_surfels) {
      int const finest = level_count - 1;
      auto local_surfels = lbm3d::ReadRefinedSurfelBoxes(
          directory, package, layouts[finest].mapping);
      auto local_transport = lbm3d::ReadRefinedTransportBoxes(
          directory, package, layouts[finest].mapping);
      reflected_correction =
          std::make_unique<lbm3d::ibm::ReflectedTransportCorrection>(
              std::move(local_transport), local_surfels, layouts[finest].boxes,
              layouts[finest].mapping, geometries[finest], collect_loads);
    }

    lbm3d::FixedHierarchyDriver driver(parameters, std::move(definitions),
                                       std::move(geometries),
                                       std::move(layouts));
    std::vector<lbm3d::LBM3D const*> solvers;
    solvers.reserve(level_count);
    for (int level = 0; level < level_count; ++level) {
      solvers.push_back(&driver.Level(level));
    }
    std::unique_ptr<lbm3d::ibm::CompositeFluidVolumeCorrection>
        volume_correction;
    std::optional<StepLedger> ledger;
    std::vector<std::vector<lbm3d::SurfelBoxData>> fluid_boxes;
    if (reflected_correction) {
      for (int level = 0; level < level_count; ++level) {
        fluid_boxes.push_back(lbm3d::ReadRefinedFluidBoxes(
            directory, package, level,
            lbm3d::SelectLevelMapping(package, level)));
      }
    }
    driver.Run(
        [&](lbm3d::FixedHierarchyDriver const& current_driver) {
          if (!reflected_correction || !collect_loads) {
            return;
          }
          auto const local_force =
              reflected_correction->AccumulatedLocalBodyImpulse();
          auto const local_torque =
              reflected_correction->AccumulatedLocalBodyTorqueImpulse();
          double loads[6]{local_force[0],  local_force[1],  local_force[2],
                          local_torque[0], local_torque[1], local_torque[2]};
          for (double& value : loads) {
            amrex::ParallelDescriptor::ReduceRealSum(value);
            value /= current_driver.Level(0).TimeStep();
            AMREX_ALWAYS_ASSERT(std::isfinite(value));
          }
          amrex::Print() << std::setprecision(17) << "REFINED_SURFEL_LOAD step="
                         << current_driver.Level(0).Step()
                         << " force=" << loads[0] << ',' << loads[1] << ','
                         << loads[2] << " torque=" << loads[3] << ','
                         << loads[4] << ',' << loads[5] << '\n';
          if (ledger) {
            auto const fluid = FluidTotals(current_driver, *volume_correction);
            auto const incoming =
                Incoming(current_driver.Level(0), package.boundary);
            Four residual{};
            Four body_impulse{};
            Four open_exchange{};
            for (int component = 0; component < 4; ++component) {
              body_impulse[component] =
                  component == 0 ? 0.0
                                 : loads[component - 1] *
                                       current_driver.Level(0).TimeStep();
              open_exchange[component] =
                  incoming[component] - ledger->previous_outgoing[component];
              residual[component] =
                  fluid[component] - ledger->previous_fluid[component] +
                  body_impulse[component] - open_exchange[component] -
                  ledger->previous_sponge_change[component];
            }
            amrex::Print() << std::setprecision(17)
                           << "REFINED_SURFEL_LEDGER step="
                           << current_driver.Level(0).Step()
                           << " mass_residual=" << residual[0]
                           << " momentum_residual=" << residual[1] << ','
                           << residual[2] << ',' << residual[3]
                           << " fluid_mass=" << fluid[0]
                           << " body_impulse=" << body_impulse[1] << ','
                           << body_impulse[2] << ',' << body_impulse[3]
                           << " open_exchange=" << open_exchange[0] << ','
                           << open_exchange[1] << ',' << open_exchange[2] << ','
                           << open_exchange[3] << '\n';
            double const tolerance = 1.0e-9 * fluid[0];
            for (double const component : residual) {
              AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                  std::isfinite(component) && std::abs(component) <= tolerance,
                  "V13 coarse-step mass or momentum ledger does not close.");
            }
            ledger->previous_fluid = fluid;
            ledger->previous_outgoing =
                OutgoingBoundaryFlux(current_driver.Level(0), package.boundary,
                                     parameters.sponge_strengths);
            ledger->previous_sponge_change =
                SpongeNetChange(current_driver.Level(0), package.boundary,
                                parameters.sponge_strengths);
          }
          reflected_correction->ResetAccumulatedLoad();
        },
        reflected_correction.get(),
        [&](lbm3d::FixedHierarchyDriver const& initialized) {
          if (reflected_correction) {
            reflected_correction->Initialize(
                initialized.Level(level_count - 1).DistributionState());
          }
          if (fluid_boxes.empty()) {
            return;
          }
          std::vector<lbm3d::DistributionFab const*> distributions;
          std::vector<amrex::Real> cell_volumes;
          for (int level = 0; level < level_count; ++level) {
            auto const& solver = initialized.Level(level);
            distributions.push_back(&solver.DistributionState());
            amrex::Real volume = 1.0;
            for (int axis = 0; axis < 3; ++axis) {
              volume *= solver.DomainGeometry().CellSize(axis);
            }
            cell_volumes.push_back(volume);
          }
          volume_correction =
              std::make_unique<lbm3d::ibm::CompositeFluidVolumeCorrection>(
                  std::move(fluid_boxes), std::move(distributions),
                  std::move(cell_volumes));
          if (reflected_correction && collect_loads && ledger_supported) {
            ledger = StepLedger{
                FluidTotals(initialized, *volume_correction),
                OutgoingBoundaryFlux(initialized.Level(0), package.boundary,
                                     parameters.sponge_strengths),
                SpongeNetChange(initialized.Level(0), package.boundary,
                                parameters.sponge_strengths)};
          }
        });

    std::ostringstream level_steps;
    for (int level = 0; level < level_count; ++level) {
      int const expected = steps * (1 << level);
      auto const& solver = driver.Level(level);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          solver.Step() == expected &&
              std::abs(solver.Time() - driver.Level(0).Time()) <=
                  1.e-12 * std::max(1.0, driver.Level(0).Time()),
          "Refined subcycles must reach the same physical time.");
      level_steps << (level == 0 ? "" : ",") << solver.Step();
    }
    auto const moments =
        lbm3d::ComputeCompositeMoments(solvers, driver.CoveredRegions());
    auto const& coarse = driver.Level(0);
    double cell_volume = 1.0;
    for (int axis = 0; axis < 3; ++axis) {
      cell_volume *= coarse.DomainGeometry().CellSize(axis);
    }
    double const domain_volume =
        coarse.DomainGeometry().Domain().numPts() * cell_volume;
    double missing_volume = 0.0;
    double missing_mass = 0.0;
    if (volume_correction) {
      missing_volume = volume_correction->MissingFluidVolume();
      std::vector<lbm3d::PhysicalPopulationReader> readers;
      readers.reserve(level_count);
      for (auto const* solver : solvers) {
        readers.push_back(solver->MakePhysicalPopulationReader());
      }
      missing_mass = volume_correction->MissingFluidMass(readers);
    }
    double const fluid_volume = domain_volume - missing_volume;
    double const fluid_mass = moments.mass - missing_mass;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::isfinite(fluid_mass) && fluid_volume > 0.0 && fluid_mass > 0.0 &&
            fluid_mass < 2.0 * fluid_volume,
        "Composite fluid mass must be finite and physically bounded.");

    lbm3d::test::StreamHierarchyField(solvers);
    amrex::Print() << std::setprecision(17) << "REFINED_SURFEL_CHECK ranks="
                   << amrex::ParallelDescriptor::NProcs()
                   << " surfels=" << (reflected_correction ? 1 : 0)
                   << " level_steps=" << level_steps.str()
                   << " time=" << coarse.Time()
                   << " coarse_dt=" << coarse.TimeStep()
                   << " fluid_volume=" << fluid_volume
                   << " fluid_mass=" << fluid_mass << '\n';
    amrex::Print() << "REFINED_SURFEL_PASS\n";
  }
  amrex::Finalize();
  return 0;
}
