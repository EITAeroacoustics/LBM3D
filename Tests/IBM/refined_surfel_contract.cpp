#include <CasePackage.H>
#include <EbPackage.H>
#include <SurfelPackage.H>
#include <PhysicalPopulations.H>
#include <CompositeMetrics.H>
#include <FixedHierarchyDriver.H>
#include <LBM3D.H>
#include <CompositeFluidVolumeCorrection.H>
#include <D3Q19.H>
#include <PopulationStepCorrection.H>
#include <ReflectedTransportCorrection.H>
#include <SurfelData.H>
#include <Collision.H>
#include <PackageInitialState.H>

#include "../Core/RefinementFieldStream.H"
#include "WallSampleAudit.H"

#include <AMReX.H>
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
};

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

template <typename Relaxation>
Four ComputeOutgoingFlux(lbm3d::LBM3D const& coarse, Relaxation relaxation) {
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
        amrex::Real post_collision[lbm3d::d3q19::ndir];
        reader.ReadPostCollisionCell<false>(fields[box], box, i, j, k,
                                            relaxation, post_collision);
        amrex::Real outgoing[4]{};
        int const normal = i == lo_x ? -1 : 1;
        for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
          if (cx[q] * normal > 0) {
            amrex::Real const post = post_collision[q];
            outgoing[0] += post;
            outgoing[1] += cx[q] * post;
            outgoing[2] += cy[q] * post;
            outgoing[3] += cz[q] * post;
          }
        }
        return {outgoing[0], outgoing[1], outgoing[2], outgoing[3]};
      });
  Four outgoing = {amrex::get<0>(reduced), amrex::get<1>(reduced),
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

Four OutgoingBoundaryFlux(lbm3d::LBM3D const& coarse,
                          lbm3d::BoundaryConditions const& boundary) {
  Four flux{};
  if (boundary.lo[0] == lbm3d::BoundaryCondition::VelocityInlet) {
    coarse.MakePhysicalPopulationReader().WithRelaxation(
        coarse.RelaxationTime(), [&](auto relaxation) {
          flux = ComputeOutgoingFlux(coarse, relaxation);
        });
  }
  return flux;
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

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  bool passed = true;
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
    bool feedback = false;
    amrex::ParmParse("test").query("wall_feedback", feedback);
    bool collect_loads = true;
    amrex::ParmParse("test").query("collect_loads", collect_loads);
    std::string reference;
    bool bands = false;
#if LBM_ENABLE_TEST_HOOKS
    amrex::ParmParse("test").query("wall_reference", reference);
    amrex::ParmParse("test").query("wall_bands", bands);
    bool locate = false, trace = false, energy = false;
    amrex::ParmParse("test").query("wall_locate", locate);
    amrex::ParmParse("test").query("wall_trace", trace);
    amrex::ParmParse("test").query("wall_energy", energy);
    AMREX_ALWAYS_ASSERT(!(locate || trace || energy) || bands);
    AMREX_ALWAYS_ASSERT(!bands ||
                        (feedback && collect_loads && package.has_surfels));
    if (!reference.empty())
      AMREX_ALWAYS_ASSERT(feedback && collect_loads && steps == 1 &&
                          package.has_surfels &&
                          amrex::ParallelDescriptor::NProcs() == 1);
#endif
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
    amrex::Real cs;
    if (amrex::ParmParse("test").query("smagorinsky_cs", cs))
      parameters.smagorinsky_cs = cs;

    std::vector<lbm3d::CaseDefinition> definitions;
    std::vector<amrex::Geometry> geometries;
    std::vector<lbm3d::GridLayout> layouts;
    definitions.reserve(level_count);
    geometries.reserve(level_count);
    layouts.reserve(level_count);
    for (int level = 0; level < level_count; ++level) {
      auto const& boxes = lbm3d::LevelBoxes(package, level);
      lbm3d::GridLayout layout{boxes, amrex::DistributionMapping(boxes)};
      definitions.push_back(
          lbm3d::MakePackageCaseDefinition(package, directory, level, layout));
      geometries.push_back(lbm3d::LevelGeometry(package, level));
      layouts.push_back(std::move(layout));
    }

    std::unique_ptr<lbm3d::ibm::ReflectedTransportCorrection>
        reflected_correction;
    std::vector<std::vector<lbm3d::SurfelBoxData>> fluid_boxes;
    std::unique_ptr<lbm3d::tests::WallSampleAudit> wall_audit;
    if (package.has_surfels) {
      int const finest = level_count - 1;
      for (int level = 0; level < level_count; ++level) {
        fluid_boxes.push_back(lbm3d::ReadRefinedFluidBoxes(
            directory, package, level, layouts[level].mapping));
      }
      auto local_transport =
          lbm3d::ReadEbBlocks(directory, package, layouts[finest].mapping);
      std::vector<lbm3d::case_io::WallStencil> stencils;
      if (amrex::ParallelDescriptor::NProcs() == 1)
        for (auto const& block : local_transport)
          stencils.insert(stencils.end(), block.stencils.begin(),
                          block.stencils.end());
#if LBM_ENABLE_TEST_HOOKS
      // Inject after package validation so this exercises runtime failure
      // propagation, not the static stencil validator.
      bool invalid_sample = false;
      amrex::ParmParse("test").query("invalid_wall_sample", invalid_sample);
      if (invalid_sample) {
        AMREX_ALWAYS_ASSERT(feedback &&
                            amrex::ParallelDescriptor::NProcs() == 1);
        for (auto& block : local_transport)
          if (!block.stencils.empty()) {
            block.stencils.front().distance = 0.;
            break;
          }
      }
      std::unique_ptr<lbm3d::tests::WallLiveAudit> live;
      int sampling =
          !local_transport.empty() && local_transport.front().wall_sampling;
      amrex::ParallelDescriptor::ReduceIntMax(sampling);
      AMREX_ALWAYS_ASSERT(reference.empty() || (sampling && !invalid_sample));
      AMREX_ALWAYS_ASSERT(!bands || (sampling && !invalid_sample));
      if (sampling) {
        live = std::make_unique<lbm3d::tests::WallLiveAudit>(
            local_transport, package.eb_subdivisions, layouts[finest].boxes,
            layouts[finest].mapping, geometries[finest], feedback,
            collect_loads);
        if (bands)
          live->EnableBands(local_transport, locate, trace, energy);
        if (!reference.empty()) {
          std::vector<lbm3d::case_io::WallStencil> rows;
          if (reference == directory) {
            rows = stencils;
          } else {
            auto const base = lbm3d::ReadCasePackage(reference);
            AMREX_ALWAYS_ASSERT(
                lbm3d::LevelCount(base) == level_count &&
                base.eb_subdivisions == package.eb_subdivisions &&
                lbm3d::LevelBoxes(base, finest) == layouts[finest].boxes &&
                lbm3d::LevelGeometry(base, finest).CellSize(0) ==
                    geometries[finest].CellSize(0));
            for (auto const& block :
                 lbm3d::ReadEbBlocks(reference, base, layouts[finest].mapping))
              rows.insert(rows.end(), block.stencils.begin(),
                          block.stencils.end());
          }
          live->study.emplace(std::move(rows), stencils, layouts[finest].boxes,
                              package.eb_subdivisions,
                              geometries[finest].CellSize(0));
        }
      }
#endif
      reflected_correction =
          std::make_unique<lbm3d::ibm::ReflectedTransportCorrection>(
              std::move(local_transport), fluid_boxes.back(),
              layouts[finest].boxes, layouts[finest].mapping,
              geometries[finest], collect_loads,
              feedback ? package.eb_subdivisions : 0);
      if (reflected_correction->HasWallSampling())
        wall_audit = std::make_unique<lbm3d::tests::WallSampleAudit>(
            *reflected_correction, std::move(stencils));
#if LBM_ENABLE_TEST_HOOKS
      if (wall_audit)
        wall_audit->SetLive(std::move(live));
#endif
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
                  body_impulse[component] - open_exchange[component];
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
                  "EB2 coarse-step mass or momentum ledger does not close.");
            }
            ledger->previous_fluid = fluid;
            ledger->previous_outgoing =
                OutgoingBoundaryFlux(current_driver.Level(0), package.boundary);
          }
          reflected_correction->ResetAccumulatedLoad();
        },
        wall_audit
            ? static_cast<lbm3d::PopulationStepCorrection*>(wall_audit.get())
            : reflected_correction.get(),
        [&](lbm3d::FixedHierarchyDriver const& initialized) {
          if (reflected_correction) {
            reflected_correction->Initialize(
                initialized.Level(level_count - 1).DistributionState());
#if LBM_ENABLE_TEST_HOOKS
            if (wall_audit) {
              auto const& finest = initialized.Level(level_count - 1);
              wall_audit->Enable(finest.DistributionState(),
                                 finest.DomainGeometry(), finest.TimeStep(),
                                 fluid_boxes.back());
            }
#endif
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
                OutgoingBoundaryFlux(initialized.Level(0), package.boundary)};
          }
        });

#if LBM_ENABLE_TEST_HOOKS
    if (wall_audit) {
      auto const& finest = driver.Level(level_count - 1);
      wall_audit->Finish(finest.Step(), finest.DistributionState(),
                         finest.MakePhysicalPopulationReader());
    }
#endif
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
    lbm3d::CompositeStateSampler const sampler(driver);
    auto const state = sampler.CheckState();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        state.Valid(), "Invalid final physical state at level " +
                           std::to_string(state.level) + ", direction " +
                           std::to_string(state.first_direction) + ".");
    auto const moments = sampler.Moments();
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

    // A sampling sweep compares sparse observations, never exports fields.
    if (reference.empty() && !bands)
      lbm3d::test::StreamHierarchyField(solvers);
    amrex::Print() << std::setprecision(17) << "REFINED_SURFEL_CHECK ranks="
                   << amrex::ParallelDescriptor::NProcs()
                   << " surfels=" << (reflected_correction ? 1 : 0)
                   << " level_steps=" << level_steps.str()
                   << " time=" << coarse.Time()
                   << " coarse_dt=" << coarse.TimeStep()
                   << " fluid_volume=" << fluid_volume
                   << " fluid_mass=" << fluid_mass << '\n';
#if LBM_ENABLE_TEST_HOOKS
    passed = !wall_audit || wall_audit->Passed();
#endif
    amrex::Print() << (passed ? "REFINED_SURFEL_PASS\n"
                              : "REFINED_SURFEL_REJECTED wall_balance\n");
  }
  amrex::Finalize();
  return passed ? 0 : 1;
}
