#include "LBM3D.H"
#include "AAWorkPlan.H"
#include "CollectiveCallback.H"
#include "HaloExchange.H"
#include "InitialStateWriter.H"
#include "OpenBoundary.H"
#include "PhysicalPopulationValidation.H"
#include "PhysicalPopulations.H"
#include "ReflectingBoundary.H"
#include "ChannelWall.H"

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_Math.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Periodicity.H>
#include <AMReX_Print.H>

#include <D3Q19.H>
#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <string>

using namespace amrex;

namespace lbm3d {

namespace {

Long CountInvalidSpongeStrength(MultiFab const& strength) {
  auto const values = strength.const_arrays();
  return ParReduce(
      TypeList<ReduceOpSum>{}, TypeList<Long>{}, strength, IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> GpuTuple<Long> {
        Real const value = values[box](i, j, k, 0);
        return {Math::isfinite(value) && value >= 0.0 ? Long(0) : Long(1)};
      });
}

void FillSpongeReference(Real* values, detail::PopulationStencil stencil,
                         EquilibriumSponge ref) {
  ParallelFor(d3q19::ndir, [=] AMREX_GPU_DEVICE(int q) noexcept {
    values[q] =
        Equilibrium(stencil.weights[q], stencil.cx[q], stencil.cy[q],
                    stencil.cz[q], ref.reference_density, ref.reference_ux,
                    ref.reference_uy, ref.reference_uz);
  });
}

} // namespace

void InitialStateWriter::FillFromMacroField(
    amrex::MultiFab const& macro_field) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !m_filled && macro_field.nComp() == 4 &&
          macro_field.nGrowVect() == amrex::IntVect(0) &&
          macro_field.boxArray() == m_distribution.boxArray() &&
          macro_field.DistributionMap() == m_distribution.DistributionMap(),
      "Initial macro field layout must match the distribution layout. "
      "Use zero ghost cells in every direction.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      macro_field.arena()->isHostAccessible(),
      "Initial macro field must use a host-accessible Arena; allocate it "
      "with amrex::The_Cpu_Arena() before FillFromMacroField.");
  m_filled = true;
  auto const stencil = detail::MakePopulationStencil();
  amrex::Gpu::DeviceVector<amrex::Real> device_macro;
  for (amrex::MFIter mfi(m_distribution, false); mfi.isValid(); ++mfi) {
    auto const& host_fab = macro_field[mfi];
    amrex::Box const& box = mfi.validbox();
    auto const points = box.numPts();
    device_macro.resize(4 * points);
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, host_fab.dataPtr(),
                     host_fab.dataPtr() + 4 * points, device_macro.begin());
    auto const* values = device_macro.data();
    auto const f = m_distribution[mfi].array();
    auto const lo = box.smallEnd();
    int const nx = box.length(0);
    int const ny = box.length(1);
    auto const force_impulse = m_force_impulse;
    auto const force_mask = m_force_mask;
    int const local_box = m_distribution.localindex(mfi.index());
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      amrex::Long const index =
          static_cast<amrex::Long>(i - lo[0]) +
          static_cast<amrex::Long>(nx) *
              ((j - lo[1]) + static_cast<amrex::Long>(ny) * (k - lo[2]));
      Moments const macro{values[index], values[points + index],
                          values[2 * points + index],
                          values[3 * points + index]};
      auto const impulse = force_mask.Active(local_box, i, j, k)
                               ? amrex::GpuArray<amrex::Real, 3>{0.0, 0.0, 0.0}
                               : force_impulse;
      StoreEquilibrium(f, i, j, k, macro, impulse, stencil.weights, stencil.cx,
                       stencil.cy, stencil.cz);
    });
    amrex::Gpu::streamSynchronize();
  }
}

void LBM3D::InitData() { InitWithWorkspace(nullptr); }

void LBM3D::InitWithWorkspace(detail::PopulationStaging* workspace) {
  if (m_init_started) {
    throw std::logic_error(
        "LBM3D is already initialized; create a new solver instance.");
  }
  m_init_started = true;
  ValidateSpongeStrength();
  auto stencil = detail::MakePopulationStencil();
  // The sparse field is collective, but only ranks owning patches need
  // sponge collisions. Keep global validation and rank-local planning apart.
  bool const local_sponge =
      m_sponge_strength && m_sponge_strength->local_size() != 0;
  if (local_sponge) {
    m_sponge_reference.resize(d3q19::ndir);
    FillSpongeReference(m_sponge_reference.data(), stencil,
                        m_equilibrium_sponge);
    m_equilibrium_sponge.reference_values = m_sponge_reference.data();
  }
  m_stencil.resize(1);
  Gpu::copy(Gpu::hostToDevice, &stencil, &stencil + 1, m_stencil.begin());

  DefineState(workspace);
  // The distribution owns its box layout; exchange plans keep derived tags.
  m_grid_layout = {};
  m_aa_plan = std::make_unique<detail::AAWorkPlan>();
  if (local_sponge)
    BuildSpongePatchPlan();
  // Whole-level fusion uses the same size boundary as split interiors.
  // Keep the direct Array4 path when any local box is large.
  auto const& indices = m_distribution.IndexArray();
  // AMReX uses an int for the product of blocks per box and local boxes.
  constexpr Long max_groups =
      detail::aa_regular_box_cells / detail::aa_group_size;
  m_aa_plan->fuse_small_boxes =
      !local_sponge && indices.size() > 1 &&
      Long(indices.size()) * max_groups < std::numeric_limits<int>::max() &&
      std::all_of(
          indices.begin(), indices.end(),
          [&](int index) {
            return m_distribution.boxArray()[index].numPts() <
                   detail::aa_regular_box_cells;
          });
  InitialStateWriter writer(m_distribution, m_geometry, m_force_impulse,
                            CurrentSpongeForceMask());
  auto const comm = ParallelDescriptor::Communicator();
  detail::CallbackFailure failure;
  int const code =
      failure.Capture(comm, "LBM3D initial_condition", m_step, [&] {
        m_initial_condition(writer);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            writer.IsFilled(), "CaseDefinition initial_condition must "
                               "initialize or restore the state");
      });
  m_initial_condition = {};
  int const step = writer.CompletedSteps();
  if (ParallelDescriptor::NProcs() > 1) {
    // Agree on callback success and the restored clock in the same reduction
    // before any rank reads the field or starts an odd-step halo exchange.
    int extrema[3] = {step, -step, code};
    ParallelDescriptor::ReduceIntMax(extrema, 3);
    failure.Rethrow(comm, extrema[2]);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        extrema[0] == -extrema[1],
        "Initial AA step must match on every MPI rank.");
  }
  m_step = step;
  if (m_step % 2) {
    // A completed even-indexed step leaves reversed slots. Fill the
    // inter-box links first, then reconstruct missing exterior links.
    m_initialized = true;
    FillHaloAfterEvenStep();
    m_initialized = false;
    detail::CollectiveCallback(comm, "LBM3D after_halo", m_step,
                               writer.m_after_halo);
  }
  ValidateInitialFields();
  m_initialized = true;
}

void LBM3D::ValidateSpongeStrength() const {
  Long checks[2] = {m_sponge_strength ? Long(1) : Long(0),
                    m_sponge_strength
                        ? CountInvalidSpongeStrength(*m_sponge_strength)
                        : Long(0)};
  ParallelDescriptor::ReduceLongSum(checks, 2);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      checks[0] == 0 || checks[0] == ParallelDescriptor::NProcs(),
      "CaseDefinition.sponge_strength must be present on every MPI rank or "
      "absent on all ranks.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      checks[1] == 0,
      "Sponge strength field contains nonfinite or negative coefficients; "
      "regenerate the case package or correct CaseDefinition.sponge_strength.");
}

void LBM3D::ValidateInitialFields() const {
  Long invalid_cells = detail::CountInvalidPhysicalCells(
      m_distribution, CurrentPhysicalReader(), detail::NoCoveredCells{});
  ParallelDescriptor::ReduceLongSum(invalid_cells);
  if (invalid_cells != 0) {
    throw std::runtime_error(
        "LBM3D initial state has nonfinite values, nonpositive density, or "
        "nonpositive populations. invalid_cells=" +
        std::to_string(invalid_cells) +
        "; check the initial density and velocity supplied by the case.");
  }
}

void LBM3D::DefineState(detail::PopulationStaging* workspace) {
  auto const& ba = m_grid_layout.boxes;
  auto const& mapping = m_grid_layout.mapping;
  m_distribution.define(ba, mapping, d3q19::ndir, nghost);
  amrex::Print() << "LBM_STORAGE mode=aa f_ncomp=" << m_distribution.nComp()
                 << " f_ngrow=" << m_distribution.nGrow()
                 << " f_bytes=" << sizeof(Population)
                 << " f_representation=" << population_representation
                 << " macro_ncomp=0 macro_ngrow=0\n";
  IntVect period(0);
  bool has_reflecting_face = false;
  for (int d = 0; d < 3; ++d) {
    if (m_boundary.lo[d] == BoundaryCondition::Periodic) {
      period[d] = m_geometry.Domain().length(d);
    }
    has_reflecting_face |= IsReflectingBoundary(m_boundary.lo[d]) ||
                           IsReflectingBoundary(m_boundary.hi[d]);
  }
  m_halo_exchange = std::make_unique<HaloExchange>(
      m_distribution, Periodicity(period), workspace);
  if (m_channel_wall) {
    m_channel_wall->Define(m_distribution, m_geometry.Domain(), m_dt);
  } else if (has_reflecting_face) {
    m_reflecting_boundary = std::make_unique<ReflectingBoundary>(
        m_distribution, m_geometry.Domain(), m_boundary);
  }
  if (HasOpenBoundary(m_boundary)) {
    m_open_boundary = std::make_unique<OpenBoundary>(
        m_distribution, m_geometry.Domain(), m_boundary);
  }
}

} // namespace lbm3d
