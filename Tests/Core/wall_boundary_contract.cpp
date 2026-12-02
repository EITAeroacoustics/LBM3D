#include "TestMesh.H"

#include <AMReX.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_Gpu.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <D3Q19.H>
#include <LBM3D.H>
#include <InitialStateWriter.H>
#include <SolverInput.H>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

namespace {

struct Macro {
  amrex::Real rho;
  amrex::Real ux;
  amrex::Real uy;
  amrex::Real uz;
};

amrex::Long CheckWallLinks(lbm3d::LBM3D const& solver,
                           lbm3d::BoundaryConditions const& boundary) {
  auto const& f = solver.DistributionState();
  auto const& domain = solver.DomainGeometry().Domain();
  amrex::GpuArray<int, 3> lo{}, hi{}, wall_lo{}, wall_hi{};
  for (int d = 0; d < 3; ++d) {
    lo[d] = domain.smallEnd(d);
    hi[d] = domain.bigEnd(d);
    wall_lo[d] = boundary.lo[d] == lbm3d::BoundaryCondition::NoSlipWall;
    wall_hi[d] = boundary.hi[d] == lbm3d::BoundaryCondition::NoSlipWall;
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
          bool const crosses =
              (wall_lo[0] && ni < lo[0]) || (wall_hi[0] && ni > hi[0]) ||
              (wall_lo[1] && nj < lo[1]) || (wall_hi[1] && nj > hi[1]) ||
              (wall_lo[2] && nk < lo[2]) || (wall_hi[2] && nk > hi[2]);
          if (crosses &&
              arrays[box](ni, nj, nk, q) != arrays[box](i, j, k, opposite[q])) {
            ++count;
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
        return {physical.ReadMoments(arrays[box], i, j, k).rho};
      });
  amrex::ParallelDescriptor::ReduceRealSum(mass);
  return mass;
}

std::uint64_t FieldFingerprint(lbm3d::DistributionFab const& f) {
  std::uint64_t local = 0;
  for (amrex::MFIter mfi(f, false); mfi.isValid(); ++mfi) {
    auto const& fab = f[mfi];
    auto const& full = fab.box();
    auto const& valid = mfi.validbox();
    std::size_t const cells = static_cast<std::size_t>(full.numPts());
    amrex::Gpu::PinnedVector<lbm3d::Population> host(cells * f.nComp());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, fab.dataPtr(),
                     fab.dataPtr() + host.size(), host.begin());
    amrex::Gpu::streamSynchronizeAll();
    std::uint64_t hash = 14695981039346656037ULL;
    hash = (hash ^ static_cast<std::uint64_t>(mfi.index())) * 1099511628211ULL;
    for (int q = 0; q < f.nComp(); ++q) {
      for (int k = valid.smallEnd(2); k <= valid.bigEnd(2); ++k) {
        for (int j = valid.smallEnd(1); j <= valid.bigEnd(1); ++j) {
          for (int i = valid.smallEnd(0); i <= valid.bigEnd(0); ++i) {
            std::size_t const index =
                static_cast<std::size_t>(q) * cells +
                static_cast<std::size_t>(k - full.smallEnd(2)) *
                    full.length(1) * full.length(0) +
                static_cast<std::size_t>(j - full.smallEnd(1)) *
                    full.length(0) +
                static_cast<std::size_t>(i - full.smallEnd(0));
            std::uint64_t bits = 0;
            std::memcpy(&bits, &host[index], sizeof(lbm3d::Population));
            hash = (hash ^ bits) * 1099511628211ULL;
          }
        }
      }
    }
    local ^= hash;
  }
  std::uint64_t global = 0;
  MPI_Allreduce(&local, &global, 1, MPI_UINT64_T, MPI_BXOR,
                amrex::ParallelContext::CommunicatorSub());
  return global;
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
    } else if (scenario == "unpaired") {
      case_definition.boundary.hi[2] = lbm3d::BoundaryCondition::NoSlipWall;
    } else {
      amrex::Abort("Unknown test.boundary.");
    }
    auto const boundary = case_definition.boundary;
    case_definition.initial_condition = [](lbm3d::InitialStateWriter& writer) {
      writer.Fill([] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        return Macro{1.0 + 0.0001 * (i + 2 * j + 3 * k), 0.01 + 0.0001 * i,
                     -0.005 + 0.0001 * j, 0.02 + 0.0001 * k};
      });
    };

    auto mesh = ReadTestMesh();
    lbm3d::LBM3D solver(lbm3d::ReadSolverParameters().nu,
                        std::move(case_definition), mesh.geometry, mesh.info);
    solver.InitData();
    amrex::Real const initial_mass = solver.TotalMass();
    for (int step = 1; step <= 11; ++step) {
      solver.AdvanceOneStep();
      amrex::Long const mismatches = CheckWallLinks(solver, boundary);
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
      if (step == 1 || step == 2 || step == 10 || step == 11) {
        amrex::Print() << "WALL_FIELD_HASH scenario=" << scenario
                       << " step=" << step << " value="
                       << FieldFingerprint(solver.DistributionState()) << '\n';
      }
    }
  }
  amrex::Finalize();
}
