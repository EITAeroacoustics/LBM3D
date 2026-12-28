#include "TestMesh.H"
#include <D3Q19.H>
#include <Distribution.H>
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <SingleLevelDriver.H>
#include <GridLayout.H>
#include <FixedLevelClock.H>
#include <InitialStateWriter.H>
#include <PopulationStepCorrection.H>
#include <SolverInput.H>

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

void CheckAAStorageContract() {
  constexpr int side = 3;
  constexpr int directions = lbm3d::d3q19::ndir;
  constexpr int value_count = side * side * side * directions;
  auto const wrap = [](int value) { return (value + side) % side; };
  auto const index_of = [](int x, int y, int z, int q) {
    return ((z * side + y) * side + x) * directions + q;
  };
  std::array<lbm3d::Population, value_count> stored{};
  for (int index = 0; index < value_count; ++index) {
    int const q = index % directions;
    amrex::Real const weight =
        amrex::Real(lbm3d::d3q19::weight_numerators[q]) / 36.0;
    stored[index] = lbm3d::EncodePopulation(
        weight + amrex::Real(index + 1) * 0.00001, weight);
  }
  for (bool const even : {true, false}) {
    std::array<lbm3d::Population, value_count> permuted{};
    std::array<amrex::Real, value_count> physical_permuted{};
    std::array<int, value_count> read_count{};
    std::array<int, value_count> write_count{};
    for (int z = 0; z < side; ++z) {
      for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
          std::array<int, directions> reads{};
          std::array<int, directions> writes{};
          for (int q = 0; q < directions; ++q) {
            int const opposite = lbm3d::d3q19::opposite[q];
            int const source =
                even ? index_of(x, y, z, q)
                     : index_of(wrap(x - lbm3d::d3q19::cx[q]),
                                wrap(y - lbm3d::d3q19::cy[q]),
                                wrap(z - lbm3d::d3q19::cz[q]), opposite);
            int const target = even
                                   ? index_of(x, y, z, opposite)
                                   : index_of(wrap(x + lbm3d::d3q19::cx[q]),
                                              wrap(y + lbm3d::d3q19::cy[q]),
                                              wrap(z + lbm3d::d3q19::cz[q]), q);
            reads[q] = source;
            writes[q] = target;
            ++read_count[source];
            ++write_count[target];
            amrex::Real const source_weight =
                amrex::Real(
                    lbm3d::d3q19::weight_numerators[source % directions]) /
                36.0;
            permuted[target] = stored[source];
            physical_permuted[target] =
                lbm3d::DecodePopulation(stored[source], source_weight);
          }
          std::sort(reads.begin(), reads.end());
          std::sort(writes.begin(), writes.end());
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
              reads == writes,
              "AA parity must read and write the same 19 addresses per cell.");
        }
      }
    }
    for (int index = 0; index < value_count; ++index) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          read_count[index] == 1 && write_count[index] == 1,
          "AA parity must assign each stored value one cell owner.");
      int const q = index % directions;
      amrex::Real const weight =
          amrex::Real(lbm3d::d3q19::weight_numerators[q]) / 36.0;
      amrex::Real const decoded =
          lbm3d::DecodePopulation(permuted[index], weight);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          std::memcmp(&decoded, &physical_permuted[index], sizeof(decoded)) ==
              0,
          "AA slot permutation must commute with rest-deviation decoding.");
    }
  }
}

struct RestState {
  amrex::Real rho;
  amrex::Real ux;
  amrex::Real uy;
  amrex::Real uz;
};

// A periodic rest state has the same encoding in both AA phases. The
// ordinary halo exchange supplies every off-box link on an odd restart.
void RestorePeriodicRest(lbm3d::InitialStateWriter& writer, int step) {
  writer.RestoreRaw(step, [](lbm3d::DistributionFab& state) {
    for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
      auto const weight = amrex::Real(lbm3d::d3q19::weight_numerators[q]) /
                          lbm3d::d3q19::weight_denominator;
      state.setVal(lbm3d::EncodePopulation(weight, weight), q, 1, 0);
    }
    return [] {};
  });
}

class ThrowingCorrection final : public lbm3d::PopulationStepCorrection {
public:
  bool RequiresSpongeFreeLevel() const override { return false; }
  void Prepare(lbm3d::DistributionFab const&,
               lbm3d::PhysicalPopulationReader const&, amrex::Real,
               bool) override {}

  void Apply(lbm3d::DistributionFab&, bool) override {
    throw std::runtime_error("Intentional correction failure.");
  }
};

} // namespace

static_assert(lbm3d::detail::Substeps(0) == 1);
static_assert(lbm3d::detail::Substeps(3) == 8);
static_assert(lbm3d::detail::LevelStep(268435455, 3) == 2147483640);
static_assert(lbm3d::detail::LevelStep(2, 30) == 2147483648LL);
static_assert(lbm3d::detail::MaxCoarseStep(31) == 1);

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    CheckAAStorageContract();
    std::string mode;
    amrex::ParmParse("test").get("mode", mode);
    if (mode == "wall_restart_limit") {
      lbm3d::SolverParameters wall(0.06);
      wall.wall_time_limit_s = 1;
      auto const almost = wall.PlanStop(4, 1., 268435454);
      AMREX_ALWAYS_ASSERT(!almost.KnownEnd() && almost.limit == 268435455);
      wall.max_step = 268435455;
      auto const zero = wall.PlanStop(4, 1., 268435455);
      AMREX_ALWAYS_ASSERT(zero.KnownEnd() && zero.end == 268435455);
      wall.max_step.reset();
      wall.PlanStop(4, 1., 268435455);
      amrex::Abort("Wall-only restart accepted an exhausted clock.");
    }
    auto mesh = ReadTestMesh();
    lbm3d::CaseDefinition case_definition;
    if (mode == "empty_rank_step_mismatch") {
      // Even an empty rank must agree on the absolute step, not just parity.
      mesh.layout.boxes = amrex::BoxArray(mesh.geometry.Domain());
      mesh.layout.mapping = amrex::DistributionMapping(amrex::Vector<int>{0});
    }
    if (mode == "invalid_boundary") {
      case_definition.boundary.lo[0] =
          static_cast<lbm3d::BoundaryCondition>(99);
      case_definition.boundary.hi[0] =
          static_cast<lbm3d::BoundaryCondition>(99);
    }
    if (mode == "undersized_open_domain") {
      case_definition.boundary.lo[0] = lbm3d::BoundaryCondition::VelocityInlet;
      case_definition.boundary.hi[0] = lbm3d::BoundaryCondition::DensityOutlet;
    }
    if (mode == "open_boundary_with_force") {
      case_definition.boundary.lo[0] = lbm3d::BoundaryCondition::VelocityInlet;
      case_definition.boundary.hi[0] = lbm3d::BoundaryCondition::DensityOutlet;
      case_definition.uniform_body_force.x = 1.e-4;
    }
    if (mode == "force_impulse_overflow") {
      case_definition.uniform_body_force.x = 1.e308;
    }
    if (mode == "sponge_presence_mismatch") {
      auto strength = std::make_shared<amrex::MultiFab>(
          mesh.layout.boxes, mesh.layout.mapping, 1, 0);
      strength->setVal(0.1);
      if (amrex::ParallelDescriptor::MyProc() == 0) {
        case_definition.sponge_strength = std::move(strength);
        case_definition.sponge_reference =
            lbm3d::SpongeReferenceState{1.0, {0.0, 0.0, 0.0}};
      }
    }
    if (mode != "missing_initial_condition") {
      case_definition.initial_condition =
          [mode](lbm3d::InitialStateWriter& writer) {
            if (mode == "restart_parity_mismatch" ||
                mode == "empty_rank_step_mismatch") {
              int const other_step = mode == "restart_parity_mismatch" ? 1 : 2;
              RestorePeriodicRest(
                  writer,
                  amrex::ParallelDescriptor::MyProc() == 0 ? 0 : other_step);
              return;
            }
            if (mode == "restart_time_before" || mode == "restart_time_equal") {
              RestorePeriodicRest(writer, 3);
              return;
            }
            if (mode == "step_limit") {
              RestorePeriodicRest(writer, std::numeric_limits<int>::max() - 1);
              return;
            }
            if (mode == "sponge_presence_mismatch") {
              amrex::Abort("Mismatched sponge reached initial-field callback.");
            }
            if (mode == "partial_domain") {
              amrex::Abort("Invalid grid reached initial-field callback.");
            }
            if (mode == "fill_missing") {
              return;
            }
            if (mode == "device_macro_field") {
              amrex::BoxArray boxes(writer.Geom().Domain());
              amrex::DistributionMapping mapping(boxes);
              amrex::MultiFab macros(
                  boxes, mapping, 4, 0,
                  amrex::MFInfo().SetArena(amrex::The_Device_Arena()));
              writer.FillFromMacroField(macros);
              return;
            }
            RestState initial{1.0, 0.0, 0.0, 0.0};
            if (mode == "zero_density" ||
                mode == "catch_invalid_initial_state") {
              initial.rho = 0.0;
            }
            if (mode == "nonfinite_velocity") {
              initial.ux = std::numeric_limits<amrex::Real>::quiet_NaN();
            }
            if (mode == "negative_population") {
              initial.ux = 0.9;
            }
            auto const rest = [initial] AMREX_GPU_DEVICE(
                                  int, int, int) noexcept { return initial; };
            writer.Fill(rest);
            if (mode == "fill_twice") {
              writer.Fill(rest);
            }
          };
    }

    if (mode == "step_limit") {
      lbm3d::LBM3D solver(lbm3d::ReadSolverInput().parameters.nu, {},
                          std::move(case_definition), mesh.geometry,
                          std::move(mesh.layout));
      solver.InitData();
      solver.AdvanceOneStep();
      AMREX_ALWAYS_ASSERT(solver.Step() == std::numeric_limits<int>::max());
      amrex::Print() << "LAST_AA_STEP_REACHED" << std::endl;
      solver.AdvanceOneStep();
    } else if (mode == "failed_step_retry") {
      lbm3d::LBM3D solver(lbm3d::ReadSolverInput().parameters.nu, {},
                          std::move(case_definition), mesh.geometry,
                          std::move(mesh.layout));
      solver.InitData();
      auto const capacity = solver.HaloCapacity();
      auto const storage = solver.StorageBytes();
      AMREX_ALWAYS_ASSERT(capacity.device >= solver.HaloDeviceBytes() &&
                          capacity.pinned >= storage.halo_per_space);
      ThrowingCorrection correction;
      bool caught = false;
      try {
        solver.AdvanceOneStep(&correction);
      } catch (std::runtime_error const& error) {
        caught = std::string(error.what()) == "Intentional correction failure.";
      }
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          caught && solver.Step() == 0,
          "A failed correction must leave the step count unchanged.");
      amrex::Print() << "CORRECTION_FAILURE_CAUGHT\n";
      solver.AdvanceOneStep();
    } else if (mode == "advance_before_init" || mode == "reader_before_init" ||
               mode == "distribution_before_init" ||
               mode == "halo_capacity_before_init" ||
               mode == "empty_core_layout" || mode == "short_mapping" ||
               mode == "invalid_mapping_owner") {
      lbm3d::GridLayout layout = mesh.layout;
      if (mode == "empty_core_layout") {
        layout.boxes = amrex::BoxArray();
      } else if (mode == "short_mapping") {
        auto owners = layout.mapping.ProcessorMap();
        owners.pop_back();
        layout.mapping = amrex::DistributionMapping(std::move(owners));
      } else if (mode == "invalid_mapping_owner") {
        auto owners = layout.mapping.ProcessorMap();
        owners[0] = amrex::ParallelDescriptor::NProcs();
        layout.mapping = amrex::DistributionMapping(std::move(owners));
      }
      lbm3d::LBM3D solver(lbm3d::ReadSolverInput().parameters.nu, {},
                          std::move(case_definition), mesh.geometry,
                          std::move(layout));
      if (mode == "advance_before_init") {
        solver.AdvanceOneStep();
      } else if (mode == "reader_before_init") {
        (void)solver.MakePhysicalPopulationReader();
      } else if (mode == "halo_capacity_before_init") {
        (void)solver.HaloCapacity();
      } else if (mode == "empty_core_layout") {
        solver.InitData();
      } else {
        (void)solver.DistributionState();
      }
    } else {
      lbm3d::GridLayout layout = mesh.layout;
      if (mode == "partial_domain") {
        amrex::Box partial = mesh.geometry.Domain();
        partial.setBig(0, partial.smallEnd(0) + partial.length(0) / 2 - 1);
        amrex::BoxArray boxes(partial);
        layout = {boxes, amrex::DistributionMapping(boxes), false};
      }
      lbm3d::SingleLevelDriver driver(lbm3d::ReadSolverInput().parameters, {},
                                      std::move(case_definition), mesh.geometry,
                                      std::move(layout));
      if (mode == "catch_invalid_initial_state") {
        bool caught_invalid_state = false;
        try {
          driver.Run();
        } catch (std::runtime_error const& error) {
          caught_invalid_state =
              std::string(error.what()).find("invalid_cells=4096") !=
              std::string::npos;
        }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            caught_invalid_state,
            "A caller must be able to catch an invalid initial state.");
        bool retry_blocked = false;
        try {
          driver.Run();
        } catch (std::logic_error const& error) {
          retry_blocked =
              std::string(error.what()).find("already initialized") !=
              std::string::npos;
        }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            retry_blocked,
            "A failed solver initialization must not restart in place.");
        amrex::Print() << "INITIAL_STATE_EXCEPTION_CAUGHT\n";
      } else if (mode == "restart_time_before" ||
                 mode == "restart_time_equal") {
        auto const reason = driver.Run({}, nullptr, [&](auto const& solver) {
          AMREX_ALWAYS_ASSERT(mode == "restart_time_equal" &&
                              solver.Step() == 3);
        });
        AMREX_ALWAYS_ASSERT(driver.Solver().Step() == 3 &&
                            std::string(reason) == "simulation_time");
      } else {
        driver.Run();
      }
      if (mode == "run_twice") {
        driver.Run();
      } else if (mode == "stop_after_threshold") {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            driver.Solver().Step() == 2,
            "stop_time must be reached by a completed step.");
      } else if (mode == "fractional_time") {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            driver.Solver().Step() == 10 && driver.Solver().Time() == 1.0,
            "Fractional dt must reach stop_time at the matching step.");
      } else if (mode == "wall_limit_only") {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            driver.Solver().Step() == 1,
            "A positive wall limit must stop after the first completed step.");
      }
    }
  }
  amrex::Finalize();
}
