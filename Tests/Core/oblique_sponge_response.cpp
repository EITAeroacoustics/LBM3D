#include "TestMesh.H"

#include <CaseData.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <PhysicalPopulations.H>
#include <SpongeData.H>

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace {

constexpr amrex::Real sound_speed = 0.5773502691896257645;
constexpr int longitudinal_mode = 2;
constexpr amrex::Real wave_number = 0.1963495408493620774; // 2*pi*2/64
constexpr int default_probe_x = 40;
constexpr int default_sponge_width_cells = 16;
constexpr int reflected_start_step = 50;
constexpr int default_last_step = 160;
constexpr int spectrum_last_step = 220;
constexpr int extended_last_step = 440;
constexpr int long_last_step = 880;

TestMesh PeriodicReferenceMesh(int last_step) {
  // The 160-step reference may reach its periodic edge but cannot return to
  // the probe in that window. Longer windows keep the packet away from it.
  int const length_x = last_step == default_last_step
                           ? 128
                           : (last_step == long_last_step ? 1024 : 384);
  amrex::Box domain(amrex::IntVect(0, 0, 0),
                    amrex::IntVect(length_x - 1, 63, 7));
  std::array<amrex::Real, 3> lo{0.0, 0.0, 0.0};
  std::array<amrex::Real, 3> hi{amrex::Real(length_x), 64.0, 8.0};
  amrex::RealBox bounds(lo, hi);
  amrex::Array<int, 3> periodic{1, 1, 1};
  amrex::Geometry geometry(domain, bounds, 0, periodic);
  amrex::BoxArray boxes(domain);
  boxes.maxSize(16);
  return {geometry, {boxes, amrex::DistributionMapping(boxes)}};
}

std::shared_ptr<amrex::MultiFab const>
OutletSponge(TestMesh const& mesh, int width, amrex::Real maximum) {
  amrex::Box const domain = mesh.geometry.Domain();
  amrex::Box outlet = domain;
  outlet.setSmall(0, domain.bigEnd(0) - width + 1);
  lbm3d::SpongeDefinition definition;
  definition.regions.push_back({outlet, 0, true, maximum});
  auto const layout = lbm3d::BuildSpongeLayout(mesh.layout.boxes, definition);
  amrex::Vector<int> owners;
  owners.reserve(layout.parent_boxes.size());
  for (int parent : layout.parent_boxes) {
    owners.push_back(mesh.layout.mapping[parent]);
  }
  auto field = std::make_shared<amrex::MultiFab>(
      layout.boxes, amrex::DistributionMapping(owners), 1, 0);
  for (amrex::MFIter mfi(*field, false); mfi.isValid(); ++mfi) {
    amrex::Box const box = mfi.validbox();
    std::vector<amrex::Real> host(box.numPts());
    std::size_t offset = 0;
    for (int k = box.smallEnd(2); k <= box.bigEnd(2); ++k) {
      for (int j = box.smallEnd(1); j <= box.bigEnd(1); ++j) {
        for (int i = box.smallEnd(0); i <= box.bigEnd(0); ++i) {
          host[offset++] = lbm3d::SpongeStrengthAt(definition, i, j, k);
        }
      }
    }
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, host.begin(), host.end(),
                     (*field)[mfi].dataPtr());
  }
  amrex::Gpu::streamSynchronize();
  return field;
}

lbm3d::CaseDefinition
WaveCase(bool open_x, int transverse_mode,
         std::shared_ptr<amrex::MultiFab const> strength = {}) {
  lbm3d::CaseDefinition definition;
  if (open_x) {
    definition.boundary.lo[0] = lbm3d::BoundaryCondition::VelocityInlet;
    definition.boundary.hi[0] = lbm3d::BoundaryCondition::PressureOutlet;
  }
  definition.sponge_strength = std::move(strength);
  if (definition.sponge_strength) {
    definition.sponge_reference =
        lbm3d::SpongeReferenceState{1.0, {0.0, 0.0, 0.0}};
  }
  definition.initial_condition =
      [transverse_mode](lbm3d::InitialStateWriter& writer) {
        amrex::Real const transverse_wave_number =
            wave_number * transverse_mode / longitudinal_mode;
        amrex::Real const direction_norm = std::hypot(
            amrex::Real(longitudinal_mode), amrex::Real(transverse_mode));
        amrex::Real const direction_x = longitudinal_mode / direction_norm;
        amrex::Real const direction_y = transverse_mode / direction_norm;
        writer.Fill([=] AMREX_GPU_DEVICE(int i, int j, int) noexcept {
          amrex::Real const x = amrex::Real(i - 32) / 8.0;
          amrex::Real const density_change =
              1.e-3 * std::exp(-x * x) *
              std::cos(wave_number * amrex::Real(i - 32) +
                       transverse_wave_number * j);
          return lbm3d::MacroscopicState{
              1.0 + density_change, sound_speed * direction_x * density_change,
              sound_speed * direction_y * density_change, 0.0};
        });
      };
  return definition;
}

struct WaveMode {
  amrex::Real right_cosine;
  amrex::Real right_sine;
  amrex::Real left_cosine;
  amrex::Real left_sine;

  amrex::Real RightAmplitude() const {
    return std::hypot(right_cosine, right_sine);
  }

  amrex::Real LeftDifference(WaveMode const& reference) const {
    // Remove the outgoing packet's intrinsic left-characteristic component.
    return std::hypot(left_cosine - reference.left_cosine,
                      left_sine - reference.left_sine);
  }
};

WaveMode ProbeMode(lbm3d::LBM3D const& solver, int transverse_mode,
                   int probe_x) {
  auto const& distribution = solver.DistributionState();
  auto const arrays = distribution.const_arrays();
  auto const physical = solver.MakePhysicalPopulationReader();
  amrex::Real const transverse_wave_number =
      wave_number * transverse_mode / longitudinal_mode;
  amrex::Real const direction_x =
      longitudinal_mode /
      std::hypot(amrex::Real(longitudinal_mode), amrex::Real(transverse_mode));
  auto const local = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum,
                      amrex::ReduceOpSum, amrex::ReduceOpSum>{},
      amrex::TypeList<amrex::Real, amrex::Real, amrex::Real, amrex::Real>{},
      distribution, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
          -> amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Real,
                             amrex::Real> {
        if (i != probe_x) {
          return {0.0, 0.0, 0.0, 0.0};
        }
        auto const macro = physical.ReadMoments(arrays[box], box, i, j, k);
        amrex::Real const density_change = macro.rho - 1.0;
        amrex::Real const x_momentum =
            macro.rho * macro.ux / (sound_speed * direction_x);
        amrex::Real const right = 0.5 * (density_change + x_momentum);
        amrex::Real const left = 0.5 * (density_change - x_momentum);
        amrex::Real const cosine = std::cos(transverse_wave_number * j);
        amrex::Real const sine = std::sin(transverse_wave_number * j);
        return {right * cosine, right * sine, left * cosine, left * sine};
      });
  amrex::Real right_cosine = amrex::get<0>(local);
  amrex::Real right_sine = amrex::get<1>(local);
  amrex::Real left_cosine = amrex::get<2>(local);
  amrex::Real left_sine = amrex::get<3>(local);
  amrex::ParallelDescriptor::ReduceRealSum(right_cosine);
  amrex::ParallelDescriptor::ReduceRealSum(right_sine);
  amrex::ParallelDescriptor::ReduceRealSum(left_cosine);
  amrex::ParallelDescriptor::ReduceRealSum(left_sine);
  amrex::Real const mode_factor = transverse_mode == 0 ? 1.0 : 2.0;
  amrex::Real const scale = mode_factor /
                            solver.DomainGeometry().Domain().length(1) /
                            solver.DomainGeometry().Domain().length(2);
  return {scale * right_cosine, scale * right_sine, scale * left_cosine,
          scale * left_sine};
}

struct WaveMeasurements {
  amrex::Real incident = 0.0;
  amrex::Real reflected = 0.0;
  amrex::Real final_reflected = 0.0;
  amrex::Real returned_square_sum = 0.0;
  int incident_step = 0;
  int reflected_step = 0;
};

void Record(int step, WaveMode mode, WaveMode reference, int final_step,
            WaveMeasurements& measurements) {
  amrex::Real const incident = mode.RightAmplitude();
  amrex::Real const reflected = mode.LeftDifference(reference);
  if (step >= 5 && step <= 45 && incident > measurements.incident) {
    measurements.incident = incident;
    measurements.incident_step = step;
  }
  if (step >= reflected_start_step && step <= final_step) {
    measurements.returned_square_sum += reflected * reflected;
    if (reflected > measurements.reflected) {
      measurements.reflected = reflected;
      measurements.reflected_step = step;
    }
  }
  if (step == final_step) {
    measurements.final_reflected = reflected;
  }
}

void PrintWaveSample(int step, WaveMode reference, WaveMode open,
                     WaveMode sponge) {
  amrex::Print() << "SPONGE_OBLIQUE_SAMPLE step=" << step
                 << " open_right_cos=" << open.right_cosine
                 << " open_right_sin=" << open.right_sine
                 << " sponge_right_cos=" << sponge.right_cosine
                 << " sponge_right_sin=" << sponge.right_sine
                 << " open_left_cos="
                 << open.left_cosine - reference.left_cosine
                 << " open_left_sin=" << open.left_sine - reference.left_sine
                 << " sponge_left_cos="
                 << sponge.left_cosine - reference.left_cosine
                 << " sponge_left_sin="
                 << sponge.left_sine - reference.left_sine << '\n';
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    auto const mesh = ReadTestMesh();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        mesh.geometry.Domain().length(0) == 64 &&
            mesh.geometry.Domain().length(1) == 64 &&
            mesh.geometry.Domain().length(2) == 8 &&
            !mesh.geometry.isPeriodic(0) && mesh.geometry.isPeriodic(1) &&
            mesh.geometry.isPeriodic(2),
        "Oblique wave fixture needs 64x64x8 with x open and y/z periodic.");
    amrex::Real sponge_maximum = 0.3;
    int sponge_width_cells = default_sponge_width_cells;
    int transverse_mode = 2;
    int probe_x = default_probe_x;
    int last_step = default_last_step;
    bool record_wave = false;
    amrex::ParmParse test_pp("test");
    test_pp.query("sponge_maximum", sponge_maximum);
    test_pp.query("sponge_width_cells", sponge_width_cells);
    test_pp.query("transverse_mode", transverse_mode);
    test_pp.query("probe_x", probe_x);
    test_pp.query("last_step", last_step);
    test_pp.query("record_wave", record_wave);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::isfinite(sponge_maximum) && sponge_maximum > 0.0 &&
            sponge_width_cells > 0 && sponge_width_cells <= 16 &&
            transverse_mode >= 0 && transverse_mode <= 2 && probe_x >= 36 &&
            probe_x <= 44 &&
            (last_step == default_last_step ||
             last_step == spectrum_last_step ||
             last_step == extended_last_step || last_step == long_last_step),
        "Oblique wave fixture needs a positive sponge maximum, a width "
        "from 1 to 16 cells, transverse mode 0, 1 or 2, probe x in 36..44, "
        "and 160, 220, 440, or 880 steps.");
    auto const reference_mesh = PeriodicReferenceMesh(last_step);
    lbm3d::LBM3D reference(0.02, WaveCase(false, transverse_mode),
                           reference_mesh.geometry, reference_mesh.layout);
    lbm3d::LBM3D open(0.02, WaveCase(true, transverse_mode), mesh.geometry,
                      mesh.layout);
    lbm3d::LBM3D sponge(
        0.02,
        WaveCase(true, transverse_mode,
                 OutletSponge(mesh, sponge_width_cells, sponge_maximum)),
        mesh.geometry, mesh.layout);
    reference.InitData();
    open.InitData();
    sponge.InitData();
    WaveMeasurements open_measurements;
    WaveMeasurements sponge_measurements;
    if (record_wave) {
      PrintWaveSample(0, ProbeMode(reference, transverse_mode, probe_x),
                      ProbeMode(open, transverse_mode, probe_x),
                      ProbeMode(sponge, transverse_mode, probe_x));
    }
    for (int step = 1; step <= last_step; ++step) {
      reference.AdvanceOneStep();
      open.AdvanceOneStep();
      sponge.AdvanceOneStep();
      if (step >= 5 || record_wave) {
        WaveMode const reference_mode =
            ProbeMode(reference, transverse_mode, probe_x);
        WaveMode const open_mode = ProbeMode(open, transverse_mode, probe_x);
        WaveMode const sponge_mode =
            ProbeMode(sponge, transverse_mode, probe_x);
        if (step == 5) {
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
              open_mode.LeftDifference(reference_mode) < 1.e-8,
              "The periodic reference must match the open run before a "
              "boundary signal can reach the probe.");
        }
        if (record_wave) {
          PrintWaveSample(step, reference_mode, open_mode, sponge_mode);
        }
        if (step >= 5) {
          Record(step, open_mode, reference_mode, last_step, open_measurements);
          Record(step, sponge_mode, reference_mode, last_step,
                 sponge_measurements);
        }
      }
    }
    amrex::Real const open_ratio =
        open_measurements.reflected / open_measurements.incident;
    amrex::Real const sponge_ratio =
        sponge_measurements.reflected / sponge_measurements.incident;
    // L2 over the same return window compares the full sampled signal, not
    // just its highest peak. It is not a frequency-resolved reflectance.
    amrex::Real const open_return_l2 =
        std::sqrt(open_measurements.returned_square_sum);
    amrex::Real const sponge_return_l2 =
        std::sqrt(sponge_measurements.returned_square_sum);
    amrex::Real const window_l2_ratio = sponge_return_l2 / open_return_l2;
    amrex::Real const angle_deg = std::atan2(amrex::Real(transverse_mode),
                                             amrex::Real(longitudinal_mode)) *
                                  180.0 / std::acos(-1.0);
    amrex::Print()
        << "OBLIQUE_SPONGE angle_deg=" << angle_deg
        << " transverse_mode=" << transverse_mode
        << " sponge_width_cells=" << sponge_width_cells
        << " sponge_maximum=" << sponge_maximum
        << " open_incident=" << open_measurements.incident
        << " sponge_incident=" << sponge_measurements.incident
        << " open_incident_step=" << open_measurements.incident_step
        << " sponge_incident_step=" << sponge_measurements.incident_step
        << " open_reflected=" << open_measurements.reflected
        << " sponge_reflected=" << sponge_measurements.reflected
        << " open_final_reflected=" << open_measurements.final_reflected
        << " sponge_final_reflected=" << sponge_measurements.final_reflected
        << " open_reflected_step=" << open_measurements.reflected_step
        << " sponge_reflected_step=" << sponge_measurements.reflected_step
        << " open_ratio=" << open_ratio << " sponge_ratio=" << sponge_ratio
        << " open_return_l2=" << open_return_l2
        << " sponge_return_l2=" << sponge_return_l2
        << " window_l2_ratio=" << window_l2_ratio << '\n';
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        open_measurements.incident > 1.e-5 &&
            sponge_measurements.incident > 1.e-5 &&
            open_measurements.reflected > 1.e-4 && std::isfinite(open_ratio) &&
            std::isfinite(sponge_ratio) && std::isfinite(window_l2_ratio) &&
            open_ratio > 2.0 * sponge_ratio && window_l2_ratio < 1.0,
        "The outlet sponge must halve the returned peak and lower "
        "its window L2 amplitude relative to the same open boundary without "
        "a sponge.");
  }
  amrex::Finalize();
}
