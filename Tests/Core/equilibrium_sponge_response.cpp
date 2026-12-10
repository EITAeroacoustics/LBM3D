#include "TestMesh.H"

#include <CaseData.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <LegacySpongeProfile.H>
#include <Moments.H>
#include <PhysicalPopulations.H>
#include <SpongeData.H>

#include <LegacySpongeField.H>

#include <AMReX.H>
#include <AMReX_Array.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Math.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_RealBox.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <memory>
#include <string>
#include <utility>

namespace {

constexpr int default_sponge_width_cells = 12;
constexpr amrex::Real default_pulse_width_cells = 4.0;
constexpr int probe_x = 40;
constexpr int incident_end_step = 30;
constexpr int reflected_start_step = 80;
constexpr int reflected_end_step = 110;
constexpr amrex::Real sound_speed = 0.5773502691896257645;
constexpr std::array<amrex::Real, 3> wave_strengths{0.0, 0.15, 0.3};
constexpr amrex::Real uniform_sponge_strength = 0.2;
constexpr amrex::Real uniform_reference_density = 1.0;
constexpr amrex::Real uniform_moment_tolerance = 1.e-8;

lbm3d::Moments ProbeCenterMoments(lbm3d::LBM3D const& solver,
                                  amrex::IntVect const& probe_cell) {
  auto const& distribution = solver.DistributionState();
  auto const arrays = distribution.const_arrays();
  auto const physical = solver.MakePhysicalPopulationReader();
  amrex::GpuArray<int, 3> const probe{probe_cell[0], probe_cell[1],
                                      probe_cell[2]};
  auto const local = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum,
                      amrex::ReduceOpSum, amrex::ReduceOpSum>{},
      amrex::TypeList<amrex::Real, amrex::Real, amrex::Real, amrex::Real>{},
      distribution, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
          -> amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Real,
                             amrex::Real> {
        if (i != probe[0] || j != probe[1] || k != probe[2]) {
          return {0.0, 0.0, 0.0, 0.0};
        }
        auto const moments = physical.ReadMoments(arrays[box], i, j, k);
        return {moments.rho, moments.rho * moments.ux, moments.rho * moments.uy,
                moments.rho * moments.uz};
      });
  amrex::Real values[4] = {amrex::get<0>(local), amrex::get<1>(local),
                           amrex::get<2>(local), amrex::get<3>(local)};
  amrex::ParallelDescriptor::ReduceRealSum(values, 4);
  return {values[0], values[1] / values[0], values[2] / values[0],
          values[3] / values[0]};
}

lbm3d::Moments
NextUniformSpongeMoments(lbm3d::Moments const& current, amrex::Real tau,
                         std::array<amrex::Real, 3> const& impulse) {
  amrex::Real const half = 0.5 * uniform_sponge_strength;
  amrex::Real const corrected_density =
      (current.rho + half * uniform_reference_density) / (1.0 + half);
  amrex::Real const next_density =
      current.rho + (corrected_density - current.rho) / tau +
      uniform_sponge_strength * (uniform_reference_density - corrected_density);
  auto next_momentum = [=](amrex::Real momentum, amrex::Real force_impulse) {
    amrex::Real const corrected = momentum / (1.0 + half);
    return momentum + (corrected - momentum) / tau -
           uniform_sponge_strength * corrected + force_impulse;
  };
  return {next_density,
          next_momentum(current.rho * current.ux, impulse[0]) / next_density,
          next_momentum(current.rho * current.uy, impulse[1]) / next_density,
          next_momentum(current.rho * current.uz, impulse[2]) / next_density};
}

void CheckUniformSpongeMoments(TestMesh const& mesh,
                               lbm3d::BodyForce const& force) {
  auto strength = std::make_shared<amrex::MultiFab>(mesh.layout.boxes,
                                                    mesh.layout.mapping, 1, 0);
  strength->setVal(uniform_sponge_strength);
  lbm3d::CaseDefinition definition;
  // Periodic boundary metadata must not determine the volume source state.
  definition.boundary.outlet_density = 1.1;
  definition.boundary.inlet_velocity = {0.03, 0.01, 0.0};
  definition.uniform_body_force = force;
  definition.sponge_strength = std::move(strength);
  definition.sponge_reference =
      lbm3d::SpongeReferenceState{uniform_reference_density, {0.0, 0.0, 0.0}};
  definition.initial_condition = [](lbm3d::InitialStateWriter& writer) {
    writer.Fill([] AMREX_GPU_DEVICE(int, int, int) noexcept {
      return lbm3d::MacroscopicState{1.05, 0.02, 0.01, 0.0};
    });
  };
  amrex::Box const& domain = mesh.geometry.Domain();
  std::array<amrex::Real, 3> lo{}, hi{};
  for (int axis = 0; axis < 3; ++axis) {
    lo[axis] = mesh.geometry.ProbLo(axis);
    hi[axis] = mesh.geometry.ProbHi(axis);
  }
  amrex::Geometry const periodic_geometry(domain, amrex::RealBox(lo, hi), 0,
                                          amrex::Array<int, 3>{1, 1, 1});
  lbm3d::LBM3D solver(0.02, std::move(definition), periodic_geometry,
                      mesh.layout);
  solver.InitData();
  amrex::Real const dt = periodic_geometry.CellSize(0);
  std::array<amrex::Real, 3> const impulse{dt * force.x, dt * force.y,
                                           dt * force.z};
  lbm3d::Moments expected{1.05, 0.02, 0.01, 0.0};
  amrex::IntVect probe_cell = domain.smallEnd();
  for (int axis = 0; axis < 3; ++axis) {
    probe_cell[axis] += domain.length(axis) / 2;
  }
  // A periodic uniform field follows the Type II moment recurrence exactly;
  // Guo's half-step force is included in the physical momentum.
  for (int step = 0; step <= 2; ++step) {
    auto const actual = ProbeCenterMoments(solver, probe_cell);
    amrex::Real const density_error = std::abs(actual.rho - expected.rho);
    amrex::Real const momentum_error = std::max(
        {std::abs(actual.rho * actual.ux - expected.rho * expected.ux),
         std::abs(actual.rho * actual.uy - expected.rho * expected.uy),
         std::abs(actual.rho * actual.uz - expected.rho * expected.uz)});
    amrex::Print() << "SPONGE_UNIFORM forced="
                   << (force.x != 0.0 || force.y != 0.0 || force.z != 0.0)
                   << " step=" << step << " density_error=" << density_error
                   << " momentum_error=" << momentum_error << '\n';
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        density_error < uniform_moment_tolerance &&
            momentum_error < uniform_moment_tolerance,
        "Uniform Type II sponge moments differ from the analytic recurrence "
        "at step " +
            std::to_string(step) + ".");
    if (step < 2) {
      solver.AdvanceOneStep();
      expected =
          NextUniformSpongeMoments(expected, solver.RelaxationTime(), impulse);
    }
  }
}

lbm3d::CaseDefinition PulseCase(int sponge_width_cells,
                                amrex::Real background_ux) {
  lbm3d::CaseDefinition definition;
  definition.boundary.lo[0] = lbm3d::BoundaryCondition::VelocityInlet;
  definition.boundary.hi[0] = lbm3d::BoundaryCondition::PressureOutlet;
  definition.boundary.inlet_sponge_width_cells = sponge_width_cells;
  definition.boundary.outlet_sponge_width_cells = sponge_width_cells;
  definition.boundary.inlet_velocity[0] = background_ux;
  definition.initial_condition =
      [background_ux](lbm3d::InitialStateWriter& writer) {
        writer.Fill([background_ux] AMREX_GPU_DEVICE(int i, int, int) noexcept {
          amrex::Real const displacement = amrex::Real(i - 52) / 3.0;
          return lbm3d::MacroscopicState{
              1.0 + 1.e-3 * std::exp(-displacement * displacement),
              background_ux, 0.0, 0.0};
        });
      };
  return definition;
}

lbm3d::CaseDefinition OutgoingWaveCase(int sponge_width_cells,
                                       amrex::Real pulse_width_cells,
                                       amrex::Real background_ux) {
  lbm3d::CaseDefinition definition;
  definition.boundary.lo[0] = lbm3d::BoundaryCondition::VelocityInlet;
  definition.boundary.hi[0] = lbm3d::BoundaryCondition::PressureOutlet;
  definition.boundary.inlet_sponge_width_cells = sponge_width_cells;
  definition.boundary.outlet_sponge_width_cells = sponge_width_cells;
  definition.boundary.inlet_velocity[0] = background_ux;
  definition.initial_condition = [=](lbm3d::InitialStateWriter& writer) {
    writer.Fill([=] AMREX_GPU_DEVICE(int i, int, int) noexcept {
      amrex::Real const displacement = amrex::Real(i - 32) / pulse_width_cells;
      amrex::Real const density_change =
          1.e-3 * std::exp(-displacement * displacement);
      return lbm3d::MacroscopicState{
          1.0 + density_change, background_ux + sound_speed * density_change,
          0.0, 0.0};
    });
  };
  return definition;
}

lbm3d::CaseDefinition
LegacyWaveCase(TestMesh const& mesh, lbm3d::CaseDefinition definition,
               lbm3d::LegacySpongeStrengths const& strengths) {
  definition.sponge_strength = lbm3d::MakeLegacySpongeField(
      mesh.layout, mesh.geometry, definition.boundary, strengths);
  if (definition.sponge_strength) {
    definition.sponge_reference = lbm3d::SpongeReferenceState{
        definition.boundary.outlet_density, definition.boundary.inlet_velocity};
  }
  definition.boundary.inlet_sponge_width_cells = 0;
  definition.boundary.outlet_sponge_width_cells = 0;
  return definition;
}

lbm3d::LegacySpongeProfile WaveSpongeProfile(amrex::Box const& domain,
                                             int width,
                                             amrex::Real maximum_strength) {
  lbm3d::LegacySpongeProfile profile;
  profile.lo_x = domain.smallEnd(0);
  profile.hi_x = domain.bigEnd(0);
  profile.inlet_width = width;
  profile.outlet_width = width;
  profile.inlet_strength = maximum_strength;
  profile.outlet_strength = maximum_strength;
  return profile;
}

void FillWaveSpongeField(amrex::MultiFab& field,
                         lbm3d::LegacySpongeProfile const& profile) {
  for (amrex::MFIter mfi(field, false); mfi.isValid(); ++mfi) {
    auto const values = field[mfi].array();
    amrex::ParallelFor(mfi.validbox(),
                       [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                         values(i, j, k, 0) = profile.Strength(i);
                       });
  }
  amrex::Gpu::streamSynchronize();
}

std::shared_ptr<amrex::MultiFab const>
PrecomputedWaveSponge(TestMesh const& mesh, int sponge_width_cells,
                      amrex::Real maximum_strength) {
  amrex::Box const domain = mesh.geometry.Domain();
  amrex::Box inlet = domain;
  inlet.setBig(0, domain.smallEnd(0) + sponge_width_cells - 1);
  amrex::Box outlet = domain;
  outlet.setSmall(0, domain.bigEnd(0) - sponge_width_cells + 1);
  lbm3d::SpongeDefinition definition;
  definition.regions = {{inlet, 0, false, maximum_strength},
                        {outlet, 0, true, maximum_strength}};
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      lbm3d::SpongeDefinitionValid(definition, domain),
      "Precomputed wave sponge fixture is invalid.");
  auto const layout = lbm3d::BuildSpongeLayout(mesh.layout.boxes, definition);
  amrex::Vector<int> owners;
  owners.reserve(layout.parent_boxes.size());
  for (int parent : layout.parent_boxes) {
    owners.push_back(mesh.layout.mapping[parent]);
  }
  auto field = std::make_shared<amrex::MultiFab>(
      layout.boxes, amrex::DistributionMapping(owners), 1, 0);
  FillWaveSpongeField(
      *field, WaveSpongeProfile(domain, sponge_width_cells, maximum_strength));
  return field;
}

std::shared_ptr<amrex::MultiFab const>
DenseWaveSponge(TestMesh const& mesh, int sponge_width_cells,
                amrex::Real maximum_strength) {
  auto field = std::make_shared<amrex::MultiFab>(mesh.layout.boxes,
                                                 mesh.layout.mapping, 1, 0);
  FillWaveSpongeField(*field,
                      WaveSpongeProfile(mesh.geometry.Domain(),
                                        sponge_width_cells, maximum_strength));
  return field;
}

struct WaveAmplitudes {
  amrex::Real right;
  amrex::Real left;
};

WaveAmplitudes ProbeWave(lbm3d::LBM3D const& solver, int x,
                         amrex::Real background_ux) {
  auto const& distribution = solver.DistributionState();
  auto const arrays = distribution.const_arrays();
  auto const physical = solver.MakePhysicalPopulationReader();
  auto const local = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum>{},
      amrex::TypeList<amrex::Real, amrex::Real>{}, distribution,
      amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
          -> amrex::GpuTuple<amrex::Real, amrex::Real> {
        if (i != x) {
          return {0.0, 0.0};
        }
        auto const moments = physical.ReadMoments(arrays[box], i, j, k);
        amrex::Real const density_change = moments.rho - 1.0;
        // rho*(u-U) is the linear acoustic momentum about the base flow U.
        amrex::Real const scaled_momentum =
            moments.rho * (moments.ux - background_ux) / sound_speed;
        return {density_change + scaled_momentum,
                density_change - scaled_momentum};
      });
  amrex::Real right = amrex::get<0>(local);
  amrex::Real left = amrex::get<1>(local);
  amrex::ParallelDescriptor::ReduceRealSum(right);
  amrex::ParallelDescriptor::ReduceRealSum(left);
  auto const domain = solver.DomainGeometry().Domain();
  amrex::Real const scale =
      0.5 / amrex::Real(domain.length(1) * domain.length(2));
  return {right * scale, left * scale};
}

amrex::Real MaximumStoredDifference(lbm3d::LBM3D const& reference,
                                    lbm3d::LBM3D const& damped) {
  auto const& first = reference.DistributionState();
  auto const first_arrays = first.const_arrays();
  auto const second_arrays = damped.DistributionState().const_arrays();
  amrex::Real difference = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpMax>{}, amrex::TypeList<amrex::Real>{},
      first, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> amrex::GpuTuple<amrex::Real> {
        amrex::Real maximum = 0.0;
        for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
          amrex::Real delta = amrex::Real(first_arrays[box](i, j, k, q)) -
                              amrex::Real(second_arrays[box](i, j, k, q));
          if (delta < 0.0) {
            delta = -delta;
          }
          maximum = delta > maximum ? delta : maximum;
        }
        return {maximum};
      });
  amrex::ParallelDescriptor::ReduceRealMax(difference);
  return difference;
}

amrex::Long StoredMismatchCount(lbm3d::LBM3D const& first_solver,
                                lbm3d::LBM3D const& second_solver) {
  auto const& first = first_solver.DistributionState();
  auto const first_arrays = first.const_arrays();
  auto const second_arrays = second_solver.DistributionState().const_arrays();
  amrex::Long mismatches = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum>{}, amrex::TypeList<amrex::Long>{},
      first, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> amrex::GpuTuple<amrex::Long> {
        amrex::Long different = 0;
        for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
          lbm3d::Population const first_value = first_arrays[box](i, j, k, q);
          lbm3d::Population const second_value = second_arrays[box](i, j, k, q);
          bool same = amrex::Math::isfinite(first_value) &&
                      amrex::Math::isfinite(second_value);
          auto const* first_bytes =
              reinterpret_cast<unsigned char const*>(&first_value);
          auto const* second_bytes =
              reinterpret_cast<unsigned char const*>(&second_value);
          for (unsigned byte = 0; byte < sizeof(lbm3d::Population); ++byte) {
            same &= first_bytes[byte] == second_bytes[byte];
          }
          different += !same;
        }
        return {different};
      });
  amrex::ParallelDescriptor::ReduceLongSum(mismatches);
  return mismatches;
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    int sponge_width_cells = default_sponge_width_cells;
    amrex::Real pulse_width_cells = default_pulse_width_cells;
    amrex::Real background_ux = 0.0;
    amrex::ParmParse test_pp("test");
    test_pp.query("sponge_width_cells", sponge_width_cells);
    test_pp.query("pulse_width_cells", pulse_width_cells);
    test_pp.query("background_ux", background_ux);
    auto const mesh = ReadTestMesh();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        mesh.geometry.Domain().length(0) == 64 &&
            !mesh.geometry.isPeriodic(0) && mesh.geometry.isPeriodic(1) &&
            mesh.geometry.isPeriodic(2) && sponge_width_cells > 0 &&
            sponge_width_cells <= 16 && std::isfinite(pulse_width_cells) &&
            pulse_width_cells > 0.0 && std::isfinite(background_ux) &&
            std::abs(background_ux) <= 0.05,
        "Sponge response fixture needs 64 x cells, periodic y/z, a 1-16 "
        "cell sponge, positive pulse width and |background_ux|<=0.05.");
    CheckUniformSpongeMoments(mesh, {});
    CheckUniformSpongeMoments(mesh, {2.e-4, -1.e-4, 5.e-5});
    lbm3d::LBM3D reference(
        0.02,
        LegacyWaveCase(mesh, PulseCase(sponge_width_cells, background_ux),
                       {0.0, 0.0}),
        mesh.geometry, mesh.layout);
    lbm3d::LBM3D damped(
        0.02,
        LegacyWaveCase(mesh, PulseCase(sponge_width_cells, background_ux),
                       {0.15, 0.3}),
        mesh.geometry, mesh.layout);
    reference.InitData();
    damped.InitData();
    for (int step = 0; step < 4; ++step) {
      reference.AdvanceOneStep();
      damped.AdvanceOneStep();
    }
    amrex::Real const difference = MaximumStoredDifference(reference, damped);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::isfinite(difference) && difference > 1.e-8,
        "A nonuniform density pulse must respond to the Type II sponge.");
    amrex::Print() << "SPONGE_RESPONSE max_stored_difference=" << difference
                   << '\n';

    std::array<std::unique_ptr<lbm3d::LBM3D>, 3> waves;
    for (int index = 0; index < 3; ++index) {
      amrex::Real const strength = wave_strengths[index];
      waves[index] = std::make_unique<lbm3d::LBM3D>(
          0.02,
          LegacyWaveCase(mesh,
                         OutgoingWaveCase(sponge_width_cells, pulse_width_cells,
                                          background_ux),
                         {strength, strength}),
          mesh.geometry, mesh.layout);
    }
    for (auto& wave : waves) {
      wave->InitData();
    }
    auto precomputed_case =
        OutgoingWaveCase(sponge_width_cells, pulse_width_cells, background_ux);
    precomputed_case.boundary.inlet_sponge_width_cells = 0;
    precomputed_case.boundary.outlet_sponge_width_cells = 0;
    precomputed_case.sponge_strength =
        PrecomputedWaveSponge(mesh, sponge_width_cells, wave_strengths[1]);
    precomputed_case.sponge_reference =
        lbm3d::SpongeReferenceState{precomputed_case.boundary.outlet_density,
                                    precomputed_case.boundary.inlet_velocity};
    lbm3d::LBM3D precomputed(0.02, std::move(precomputed_case), mesh.geometry,
                             mesh.layout);
    precomputed.InitData();
    auto dense_case =
        OutgoingWaveCase(sponge_width_cells, pulse_width_cells, background_ux);
    dense_case.boundary.inlet_sponge_width_cells = 0;
    dense_case.boundary.outlet_sponge_width_cells = 0;
    dense_case.sponge_strength =
        DenseWaveSponge(mesh, sponge_width_cells, wave_strengths[1]);
    dense_case.sponge_reference = lbm3d::SpongeReferenceState{
        dense_case.boundary.outlet_density, dense_case.boundary.inlet_velocity};
    lbm3d::LBM3D dense(0.02, std::move(dense_case), mesh.geometry, mesh.layout);
    dense.InitData();
    std::array<amrex::Real, 3> incident_max{};
    std::array<amrex::Real, 3> reflected_max{};
    std::array<std::array<WaveAmplitudes, reflected_end_step + 1>, 3> samples{};
    for (int index = 0; index < 3; ++index) {
      samples[index][0] = ProbeWave(*waves[index], probe_x, background_ux);
      incident_max[index] = std::abs(samples[index][0].right);
    }
    amrex::Long route_mismatches = 0;
    amrex::Long dense_mismatches = 0;
    // The two windows bracket passage at x=40 and the return from x=63 for
    // the tested background speeds. A narrow pulse excites more frequencies.
    for (int step = 1; step <= reflected_end_step; ++step) {
      for (auto& wave : waves) {
        wave->AdvanceOneStep();
      }
      precomputed.AdvanceOneStep();
      dense.AdvanceOneStep();
      if (step == 1 || step == 2 || step == 10 || step == 109 ||
          step == reflected_end_step) {
        route_mismatches += StoredMismatchCount(*waves[1], precomputed);
        dense_mismatches += StoredMismatchCount(precomputed, dense);
      }
      if (step <= incident_end_step || step >= reflected_start_step) {
        for (int index = 0; index < 3; ++index) {
          auto const amplitude =
              ProbeWave(*waves[index], probe_x, background_ux);
          samples[index][step] = amplitude;
          if (step <= incident_end_step) {
            incident_max[index] =
                std::max(incident_max[index], std::abs(amplitude.right));
          } else {
            reflected_max[index] =
                std::max(reflected_max[index], std::abs(amplitude.left));
          }
        }
      }
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        incident_max[0] > 1.e-4 && std::isfinite(incident_max[0]),
        "The incident right-going wave must reach the probe before comparing "
        "reflections.");
    std::array<amrex::Real, 3> reflection_ratio{};
    for (int index = 0; index < 3; ++index) {
      reflection_ratio[index] = reflected_max[index] / incident_max[index];
    }
    amrex::Print() << "SPONGE_WAVE probe_x=" << probe_x
                   << " sponge_width_cells=" << sponge_width_cells
                   << " pulse_width_cells=" << pulse_width_cells
                   << " background_ux=" << background_ux
                   << " strengths=" << wave_strengths[0] << ','
                   << wave_strengths[1] << ',' << wave_strengths[2]
                   << " incident_steps=0:" << incident_end_step
                   << " reflected_steps=" << reflected_start_step << ':'
                   << reflected_end_step << " incident0=" << incident_max[0]
                   << " ratio0=" << reflection_ratio[0]
                   << " ratio015=" << reflection_ratio[1]
                   << " ratio03=" << reflection_ratio[2] << '\n';
    amrex::Print() << "SPONGE_ROUTE_EQUIVALENCE steps=1,2,10,109,110"
                   << " mismatched_populations=" << route_mismatches << '\n';
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        route_mismatches == 0,
        "The precomputed sparse field and equivalent legacy x profile must "
        "produce bitwise-identical finite AA distributions.");
    amrex::Print() << "SPONGE_DENSE_EQUIVALENCE steps=1,2,10,109,110"
                   << " mismatched_populations=" << dense_mismatches << '\n';
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        dense_mismatches == 0,
        "Sparse and dense sponge layouts with identical coefficients must "
        "produce bitwise-identical finite AA distributions.");
    constexpr amrex::Real minimum_reduction = 10.0;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::isfinite(reflection_ratio[0]) &&
            std::isfinite(reflection_ratio[1]) &&
            std::isfinite(reflection_ratio[2]) &&
            reflection_ratio[0] > minimum_reduction * reflection_ratio[1] &&
            reflection_ratio[1] > minimum_reduction * reflection_ratio[2],
        "The left-going reflection ratio must fall by at least one order of "
        "magnitude at each tested Type II sponge strength.");
    amrex::Print() << std::setprecision(17);
    for (int step = 0; step <= reflected_end_step; ++step) {
      if (step <= incident_end_step || step >= reflected_start_step) {
        amrex::Print() << "SPONGE_WAVE_SAMPLE step=" << step;
        for (int index = 0; index < 3; ++index) {
          amrex::Print() << " right" << index << '='
                         << samples[index][step].right << " left" << index
                         << '=' << samples[index][step].left;
        }
        amrex::Print() << '\n';
      }
    }
  }
  amrex::Finalize();
}
