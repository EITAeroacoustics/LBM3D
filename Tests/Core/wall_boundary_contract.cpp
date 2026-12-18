#include "TestMesh.H"
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <D3Q19.H>
#include <LBM3D.H>
#include <InitialStateWriter.H>
#include <SolverInput.H>
#include <StateStream.H>

#include <cmath>
#include <cstdlib>
#include <string>

namespace {

struct Macro {
  amrex::Real rho;
  amrex::Real ux;
  amrex::Real uy;
  amrex::Real uz;
};

amrex::Long CheckWallLinks(lbm3d::LBM3D const& solver,
                           lbm3d::BoundaryConditions const& boundary,
                           bool old_step_even) {
  auto const& f = solver.DistributionState();
  auto const& domain = solver.DomainGeometry().Domain();
  amrex::GpuArray<int, 3> lo{}, hi{}, wall_lo{}, wall_hi{};
  for (int d = 0; d < 3; ++d) {
    lo[d] = domain.smallEnd(d);
    hi[d] = domain.bigEnd(d);
    auto const lower = boundary.lo[d];
    auto const upper = boundary.hi[d];
    wall_lo[d] = (lower == lbm3d::BoundaryCondition::NoSlipWall ||
                  lower == lbm3d::BoundaryCondition::Symmetry)
                     ? static_cast<int>(lower)
                     : 0;
    wall_hi[d] = (upper == lbm3d::BoundaryCondition::NoSlipWall ||
                  upper == lbm3d::BoundaryCondition::Symmetry)
                     ? static_cast<int>(upper)
                     : 0;
  }
  amrex::GpuArray<int, lbm3d::d3q19::ndir> cx{}, cy{}, cz{}, opposite{};
  for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
    cx[q] = lbm3d::d3q19::cx[q];
    cy[q] = lbm3d::d3q19::cy[q];
    cz[q] = lbm3d::d3q19::cz[q];
    opposite[q] = lbm3d::d3q19::opposite[q];
  }
  auto const arrays = f.const_arrays();
  amrex::Long invalid = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum>{}, amrex::TypeList<amrex::Long>{}, f,
      amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> amrex::GpuTuple<amrex::Long> {
        amrex::Long count = 0;
        for (int q = 1; q < lbm3d::d3q19::ndir; ++q) {
          int const ni = i + cx[q];
          int const nj = j + cy[q];
          int const nk = k + cz[q];
          int const neighbor[3] = {ni, nj, nk};
          int crossed_axis = -1;
          int crossed_count = 0;
          bool bounce_back = false;
          for (int d = 0; d < 3; ++d) {
            int const mode = neighbor[d] < lo[d]   ? wall_lo[d]
                             : neighbor[d] > hi[d] ? wall_hi[d]
                                                   : 0;
            if (mode != 0) {
              ++crossed_count;
              crossed_axis = d;
              bounce_back |= mode == static_cast<int>(
                                         lbm3d::BoundaryCondition::NoSlipWall);
            }
          }
          if (crossed_axis < 0) {
            continue;
          }
          bounce_back |= crossed_count == 2;
          if (!bounce_back &&
              (std::abs(cx[q]) + std::abs(cy[q]) + std::abs(cz[q]) > 1)) {
            // A specular diagonal arrives at a shifted tangential cell,
            // possibly in another FAB. The independent periodic-mirror
            // contract checks those links across 1/2/4 MPI ranks.
            continue;
          }
          int reflected = opposite[q];
          if (!bounce_back) {
            int const reflected_x = crossed_axis == 0 ? -cx[q] : cx[q];
            int const reflected_y = crossed_axis == 1 ? -cy[q] : cy[q];
            int const reflected_z = crossed_axis == 2 ? -cz[q] : cz[q];
            reflected = -1;
            for (int p = 0; p < lbm3d::d3q19::ndir; ++p) {
              if (cx[p] == reflected_x && cy[p] == reflected_y &&
                  cz[p] == reflected_z) {
                reflected = p;
                break;
              }
            }
          }
          if (reflected < 0) {
            ++count;
          } else if (old_step_even) {
            count += arrays[box](i - cx[reflected], j - cy[reflected],
                                 k - cz[reflected], opposite[reflected]) !=
                     arrays[box](i, j, k, opposite[q]);
          } else {
            count +=
                arrays[box](i, j, k, reflected) != arrays[box](ni, nj, nk, q);
          }
        }
        return {count};
      });
  amrex::ParallelDescriptor::ReduceLongSum(invalid);
  return invalid;
}

amrex::Real PhysicalMass(lbm3d::LBM3D const& solver) {
  auto const& f = solver.DistributionState();
  auto const arrays = f.const_arrays();
  auto const physical = solver.MakePhysicalPopulationReader();
  amrex::Real mass = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum>{}, amrex::TypeList<amrex::Real>{}, f,
      amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> amrex::GpuTuple<amrex::Real> {
        return {physical.ReadMoments(arrays[box], box, i, j, k).rho};
      });
  amrex::ParallelDescriptor::ReduceRealSum(mass);
  auto const cell_size = solver.DomainGeometry().CellSizeArray();
  return mass * cell_size[0] * cell_size[1] * cell_size[2];
}

amrex::Real UniformSlipError(lbm3d::LBM3D const& solver) {
  auto const& f = solver.DistributionState();
  auto const arrays = f.const_arrays();
  auto const physical = solver.MakePhysicalPopulationReader();
  amrex::Real error = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpMax>{}, amrex::TypeList<amrex::Real>{}, f,
      amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> amrex::GpuTuple<amrex::Real> {
        auto const moments = physical.ReadMoments(arrays[box], box, i, j, k);
        return {amrex::max(
            amrex::max(std::abs(moments.rho - 1.0),
                       std::abs(moments.ux - 0.02)),
            amrex::max(std::abs(moments.uy - 0.01), std::abs(moments.uz)))};
      });
  amrex::ParallelDescriptor::ReduceRealMax(error);
  return error;
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    std::string scenario;
    amrex::ParmParse("test").get("boundary", scenario);
    lbm3d::CaseDefinition case_definition;
    if (scenario == "slab") {
      case_definition.boundary.lo[2] = lbm3d::BoundaryCondition::NoSlipWall;
      case_definition.boundary.hi[2] = lbm3d::BoundaryCondition::NoSlipWall;
    } else if (scenario == "channel") {
      for (int d : {0, 2}) {
        case_definition.boundary.lo[d] = lbm3d::BoundaryCondition::NoSlipWall;
        case_definition.boundary.hi[d] = lbm3d::BoundaryCondition::NoSlipWall;
      }
    } else if (scenario == "box") {
      case_definition.boundary.lo.fill(lbm3d::BoundaryCondition::NoSlipWall);
      case_definition.boundary.hi.fill(lbm3d::BoundaryCondition::NoSlipWall);
    } else if (scenario == "symmetry_slab" || scenario == "symmetry_uniform") {
      case_definition.boundary.lo[2] = lbm3d::BoundaryCondition::Symmetry;
      case_definition.boundary.hi[2] = lbm3d::BoundaryCondition::Symmetry;
    } else if (scenario == "symmetry_box") {
      case_definition.boundary.lo.fill(lbm3d::BoundaryCondition::Symmetry);
      case_definition.boundary.hi.fill(lbm3d::BoundaryCondition::Symmetry);
    } else if (scenario == "mixed_wall") {
      case_definition.boundary.lo[0] = lbm3d::BoundaryCondition::NoSlipWall;
      case_definition.boundary.hi[0] = lbm3d::BoundaryCondition::NoSlipWall;
      case_definition.boundary.lo[2] = lbm3d::BoundaryCondition::Symmetry;
      case_definition.boundary.hi[2] = lbm3d::BoundaryCondition::Symmetry;
    } else if (scenario == "unpaired") {
      case_definition.boundary.hi[2] = lbm3d::BoundaryCondition::NoSlipWall;
    } else {
      amrex::Abort("Unknown test.boundary.");
    }
    auto const boundary = case_definition.boundary;
    if (scenario == "symmetry_uniform") {
      case_definition.initial_condition =
          [](lbm3d::InitialStateWriter& writer) {
            writer.Fill([] AMREX_GPU_DEVICE(int, int, int) noexcept {
              return Macro{1.0, 0.02, 0.01, 0.0};
            });
          };
    } else {
      case_definition.initial_condition =
          [](lbm3d::InitialStateWriter& writer) {
            writer.Fill([] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
              return Macro{1.0 + 0.0001 * (i + 2 * j + 3 * k),
                           0.01 + 0.0001 * i, -0.005 + 0.0001 * j,
                           0.02 + 0.0001 * k};
            });
          };
    }

    auto mesh = ReadTestMesh();
    lbm3d::LBM3D solver(lbm3d::ReadSolverInput().parameters.nu, {},
                        std::move(case_definition), mesh.geometry, mesh.layout);
    solver.InitData();
    amrex::Real const initial_mass = solver.TotalMass();
    for (int step = 1; step <= 11; ++step) {
      solver.AdvanceOneStep();
      amrex::Long const mismatches =
          CheckWallLinks(solver, boundary, (step - 1) % 2 == 0);
      amrex::Real const mass = solver.TotalMass();
      amrex::Real const physical_mass = PhysicalMass(solver);
      amrex::Print() << "WALL_CHECK scenario=" << scenario << " step=" << step
                     << " mismatches=" << mismatches << " relative_mass_drift="
                     << std::abs(mass - initial_mass) / initial_mass
                     << " physical_mass_difference="
                     << std::abs(physical_mass - mass) / initial_mass << '\n';
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          mismatches == 0, "Wall links must copy stored values exactly.");
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          std::isfinite(mass) &&
              std::abs(mass - initial_mass) / initial_mass < 1.e-6,
          "Wall run must conserve mass.");
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          std::isfinite(physical_mass) &&
              std::abs(physical_mass - mass) / initial_mass < 1.e-8,
          "Physical populations must agree with AA storage mass.");
      if (scenario == "symmetry_uniform") {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            UniformSlipError(solver) < 1.e-6,
            "Uniform tangential flow must survive a symmetry plane.");
      }
      if ((step == 1 || step == 2 || step == 10 || step == 11) &&
          std::getenv("LBM_FIELD_FIFO") != nullptr) {
        lbm3d::StreamStateToFifo(solver);
        amrex::Print() << "WALL_FIELD_STREAM scenario=" << scenario
                       << " step=" << step << '\n';
      }
    }
  }
  amrex::Finalize();
}
