#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <array>
#include <cmath>
#include <utility>

namespace {

constexpr int transverse_cells = 16;
constexpr amrex::Real pi = 3.14159265358979323846;

struct Macro {
  amrex::Real rho;
  amrex::Real ux;
  amrex::Real uy;
  amrex::Real uz;
};

lbm3d::GridLayout MakeLayout(amrex::Box const& domain, int grid_size,
                             bool z_slab_mapping) {
  amrex::BoxArray boxes(domain);
  boxes.maxSize(grid_size);
  if (z_slab_mapping) {
    amrex::Vector<int> owners(boxes.size());
    int const ranks = amrex::ParallelDescriptor::NProcs();
    for (int box = 0; box < boxes.size(); ++box) {
      int const z_start = boxes[box].smallEnd(2) - domain.smallEnd(2);
      owners[box] = z_start * ranks / domain.length(2);
    }
    return {std::move(boxes), amrex::DistributionMapping(std::move(owners))};
  }
  amrex::DistributionMapping mapping(boxes);
  return {std::move(boxes), std::move(mapping)};
}

lbm3d::CaseDefinition MakeCase(bool symmetry, bool all_axes, int half_height,
                               bool open_x, bool open_y) {
  lbm3d::CaseDefinition definition;
  if (open_x) {
    definition.boundary.lo[0] = lbm3d::BoundaryCondition::VelocityInlet;
    definition.boundary.hi[0] = lbm3d::BoundaryCondition::DensityOutlet;
  }
  if (open_y) {
    definition.boundary.lo[1] = lbm3d::BoundaryCondition::FarField;
    definition.boundary.hi[1] = lbm3d::BoundaryCondition::FarField;
  }
  if (open_x || open_y) {
    definition.boundary.reference_velocity = {0.02, 0.01, 0.0};
  }
  if (symmetry) {
    for (int axis = all_axes ? 0 : 2; axis < 3; ++axis) {
      definition.boundary.lo[axis] = lbm3d::BoundaryCondition::Symmetry;
      definition.boundary.hi[axis] = lbm3d::BoundaryCondition::Symmetry;
    }
  }
  definition.initial_condition = [=](lbm3d::InitialStateWriter& writer) {
    writer.Fill([=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      if (all_axes) {
        int const mirror_i = i < half_height ? i : 2 * half_height - 1 - i;
        int const mirror_j = j < half_height ? j : 2 * half_height - 1 - j;
        int const mirror_k = k < half_height ? k : 2 * half_height - 1 - k;
        amrex::Real const x = pi * (mirror_i + 0.5) / half_height;
        amrex::Real const y = pi * (mirror_j + 0.5) / half_height;
        amrex::Real const z = pi * (mirror_k + 0.5) / half_height;
        return Macro{1.0 + 0.001 * std::cos(x) * std::cos(y) * std::cos(z),
                     (i < half_height ? 1.0 : -1.0) * 0.002 * std::sin(x),
                     (j < half_height ? 1.0 : -1.0) * 0.003 * std::sin(y),
                     (k < half_height ? 1.0 : -1.0) * 0.004 * std::sin(z)};
      }
      int const mirrored_k = k < half_height ? k : 2 * half_height - 1 - k;
      amrex::Real const normal_sign = k < half_height ? 1.0 : -1.0;
      amrex::Real const z_phase = pi * (mirrored_k + 0.5) / half_height;
      amrex::Real const x_phase = 2.0 * pi * i / transverse_cells;
      amrex::Real const y_phase = 2.0 * pi * j / transverse_cells;
      amrex::Real const vertical_shape = std::cos(z_phase);
      return Macro{1.0 + 0.001 * vertical_shape * std::cos(x_phase),
                   0.02 + 0.003 * vertical_shape * std::sin(x_phase),
                   0.01 + 0.002 * vertical_shape * std::cos(y_phase),
                   normal_sign * 0.002 * std::sin(z_phase) *
                       std::sin(x_phase + y_phase)};
    });
  };
  return definition;
}

amrex::Long CompareToPeriodicMirror(lbm3d::LBM3D const& half_solver,
                                    lbm3d::LBM3D const& periodic_solver) {
  auto const& periodic_distribution = periodic_solver.DistributionState();
  amrex::MultiFab periodic_physical(periodic_distribution.boxArray(),
                                    periodic_distribution.DistributionMap(),
                                    lbm3d::d3q19::ndir, 0);
  auto const periodic_reader = periodic_solver.MakePhysicalPopulationReader();
  for (amrex::MFIter mfi(periodic_physical, false); mfi.isValid(); ++mfi) {
    auto const source = periodic_distribution[mfi].const_array();
    auto const destination = periodic_physical[mfi].array();
    amrex::ParallelFor(
        mfi.validbox(), lbm3d::d3q19::ndir,
        [=] AMREX_GPU_DEVICE(int i, int j, int k, int q) noexcept {
          destination(i, j, k, q) = periodic_reader.Read(source, i, j, k, q);
        });
  }
  amrex::Gpu::streamSynchronize();

  auto const& half_distribution = half_solver.DistributionState();
  amrex::MultiFab periodic_on_half(half_distribution.boxArray(),
                                   half_distribution.DistributionMap(),
                                   lbm3d::d3q19::ndir, 0);
  periodic_on_half.ParallelCopy(periodic_physical, 0, 0, lbm3d::d3q19::ndir);
  auto const half_storage = half_distribution.const_arrays();
  auto const expected = periodic_on_half.const_arrays();
  auto const half_reader = half_solver.MakePhysicalPopulationReader();
  amrex::Long mismatches = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum>{}, amrex::TypeList<amrex::Long>{},
      half_distribution, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> amrex::GpuTuple<amrex::Long> {
        amrex::Long count = 0;
        for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
          count += half_reader.Read(half_storage[box], i, j, k, q) !=
                   expected[box](i, j, k, q);
        }
        return {count};
      });
  amrex::ParallelDescriptor::ReduceLongSum(mismatches);
  if (mismatches != 0) {
    for (int direction = 0; direction < lbm3d::d3q19::ndir; ++direction) {
      amrex::Long direction_mismatches = amrex::ParReduce(
          amrex::TypeList<amrex::ReduceOpSum>{}, amrex::TypeList<amrex::Long>{},
          half_distribution, amrex::IntVect(0),
          [=] AMREX_GPU_DEVICE(int box, int i, int j,
                               int k) noexcept -> amrex::GpuTuple<amrex::Long> {
            return {half_reader.Read(half_storage[box], i, j, k, direction) !=
                            expected[box](i, j, k, direction)
                        ? amrex::Long(1)
                        : amrex::Long(0)};
          });
      amrex::ParallelDescriptor::ReduceLongSum(direction_mismatches);
      if (direction_mismatches != 0) {
        amrex::Print() << "SYMMETRY_MIRROR_DIRECTION direction=" << direction
                       << " mismatches=" << direction_mismatches << '\n';
      }
    }
  }
  return mismatches;
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    int grid_size = 4;
    amrex::ParmParse("test").query("grid_size", grid_size);
    int all_axes = 0;
    amrex::ParmParse("test").query("all_axes", all_axes);
    int half_height = 8;
    amrex::ParmParse("test").query("half_height", half_height);
    int z_slab_mapping = 0;
    amrex::ParmParse("test").query("z_slab_mapping", z_slab_mapping);
    int open_x = 0;
    amrex::ParmParse("test").query("open_x", open_x);
    int open_y = 0;
    amrex::ParmParse("test").query("open_y", open_y);
    amrex::Box const half_domain(
        amrex::IntVect(0),
        amrex::IntVect(all_axes ? half_height - 1 : transverse_cells - 1,
                       all_axes ? half_height - 1 : transverse_cells - 1,
                       half_height - 1));
    amrex::Box const periodic_domain(amrex::IntVect(0),
                                     amrex::IntVect(transverse_cells - 1,
                                                    transverse_cells - 1,
                                                    2 * half_height - 1));
    std::array<amrex::Real, 3> const prob_lo{0.0, 0.0, 0.0};
    std::array<amrex::Real, 3> const half_prob_hi{
        amrex::Real(all_axes ? half_height : transverse_cells),
        amrex::Real(all_axes ? half_height : transverse_cells),
        amrex::Real(half_height)};
    std::array<amrex::Real, 3> const periodic_prob_hi{
        transverse_cells, transverse_cells, amrex::Real(2 * half_height)};
    amrex::Geometry half_geometry(
        half_domain, amrex::RealBox(prob_lo, half_prob_hi), 0,
        amrex::Array<int, 3>{all_axes || open_x ? 0 : 1,
                             all_axes || open_y ? 0 : 1, 0});
    amrex::Geometry periodic_geometry(
        periodic_domain, amrex::RealBox(prob_lo, periodic_prob_hi), 0,
        amrex::Array<int, 3>{open_x ? 0 : 1, open_y ? 0 : 1, 1});
    lbm3d::LBM3D half_solver(
        0.02, {},
        MakeCase(true, all_axes != 0, half_height, open_x != 0, open_y != 0),
        half_geometry, MakeLayout(half_domain, grid_size, z_slab_mapping != 0));
    lbm3d::LBM3D periodic_solver(
        0.02, {},
        MakeCase(false, all_axes != 0, half_height, open_x != 0, open_y != 0),
        periodic_geometry,
        MakeLayout(periodic_domain, grid_size, z_slab_mapping != 0));
    half_solver.InitData();
    periodic_solver.InitData();
    if (z_slab_mapping && amrex::ParallelDescriptor::NProcs() == 4) {
      bool touches_face = false;
      for (amrex::MFIter mfi(half_solver.DistributionState(), false);
           mfi.isValid(); ++mfi) {
        touches_face |= mfi.validbox().smallEnd(2) == 0 ||
                        mfi.validbox().bigEnd(2) == half_height - 1;
      }
      int ranks_without_face = touches_face ? 0 : 1;
      amrex::ParallelDescriptor::ReduceIntSum(ranks_without_face);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          ranks_without_face >= 2,
          "The slab mirror test must include ranks without a symmetry face.");
    }
    bool short_run = false;
    amrex::ParmParse("test").query("short", short_run);
    int const last_step = short_run ? 2 : 10;
    for (int step = 0; step <= last_step; ++step) {
      if (step > 0) {
        half_solver.AdvanceOneStep();
        periodic_solver.AdvanceOneStep();
      }
      if (step == 0 || step == 1 || step == 2 || step == 10) {
        amrex::Long const mismatches =
            CompareToPeriodicMirror(half_solver, periodic_solver);
        amrex::Print() << "SYMMETRY_MIRROR step=" << step
                       << " mismatches=" << mismatches << '\n';
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            mismatches == 0,
            "The symmetry half-domain differs from its periodic mirror.");
      }
    }
  }
  amrex::Finalize();
}
