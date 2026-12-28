#ifndef LBM3D_H_
#define LBM3D_H_

#include <ArrayCapacity.H>
#include <PhysicsParameters.H>
#include <AMReX_Geometry.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_GpuContainers.H>

#include <memory>

#include "CaseDefinition.H"
#include "D3Q19.H"
#include <NumericalModel.H>
#include "Distribution.H"
#include "EquilibriumSponge.H"
#include "GridLayout.H"

namespace lbm3d {

namespace detail {
struct AAWorkPlan;
class CoarseFineStateAccess;
class PopulationStaging;
} // namespace detail

class HaloExchange;
class OpenBoundary;
class PhysicalPopulationReader;
class PopulationStepCorrection;
class ReflectingBoundary;
class ChannelWall;
struct SpongeForceMask;

inline bool ChannelWallValid(BoundaryConditions const& boundary, int ny,
                             int layer) {
  return layer >= 1 && layer <= ny / 2 &&
         boundary.lo[1] == BoundaryCondition::NoSlipWall &&
         boundary.hi[1] == BoundaryCondition::NoSlipWall &&
         boundary.lo[0] == BoundaryCondition::Periodic &&
         boundary.hi[0] == BoundaryCondition::Periodic &&
         boundary.lo[2] == BoundaryCondition::Periodic &&
         boundary.hi[2] == BoundaryCondition::Periodic;
}

// Cell-volume integrated contributions over a completed interval. The
// incoming and outgoing terms are positive magnitudes, the others signed.
struct OpenMassTotals {
  double incoming, outgoing, replacement, sponge;
};

class LBM3D {
public:
  using Model = NumericalModel;
  // Each AA block owns its ghost layer, including faces shared on a rank.
  static constexpr int nghost = 1;

  // Validate lattice time scaling without allocating a distribution field.
  static amrex::Real CheckedRelaxationTime(amrex::Real nu,
                                           amrex::Geometry const& geometry);

  LBM3D(amrex::Real nu, PhysicsParameters physics,
        CaseDefinition case_definition, amrex::Geometry const& geometry,
        GridLayout grid_layout);
  ~LBM3D();

  // Call collectively on all MPI ranks. Initialize once; construct a new
  // solver after either completion or a failed initialization.
  void InitData();
  // Call collectively on all MPI ranks for each completed AA step. After a
  // failed step, discard this solver because its in-place state may be partial.
  void AdvanceOneStep(PopulationStepCorrection* correction = nullptr);

  // Planar wall force on the fluid (x,z), sampled before the last local
  // advance. Null until the first advance after initialization or restart,
  // or without a planar model. Complete reads before the next advance.
  // Face patches follow wall ownership. The device index maps local
  // face IDs to the adjacent distribution FAB, including split patches.
  struct PlanarWallView {
    amrex::MultiFab const* stress;
    int const* local_boxes;
    // Only centered reflection retains incoming edge records for diagnostics.
    amrex::iMultiFab const* arrivals = nullptr;
  };
  PlanarWallView LastPlanarWall() const;

  // Raw AA storage for reductions; its components are not always physical f_q.
  DistributionFab const& DistributionState() const;
  struct LocalStorage {
    std::size_t populations, halo_per_space, sponge;
  };
  // Query storage and halo capacity at step boundaries after InitData().
  // halo_per_space retains the logical sum of both directions (pinned bytes).
  LocalStorage StorageBytes() const;
  std::size_t HaloDeviceBytes() const;
  ArrayCapacity HaloCapacity() const;
  // Local device payload of AA, Halo and boundary plans after InitData().
  // Includes lazy AA batches once built. Excludes StorageBytes and staging.
  std::size_t PlanDeviceBytes() const;
  // The level geometry is read-only to callers.
  amrex::Geometry const& DomainGeometry() const { return m_geometry; }
  // Valid after InitData() until the next AdvanceOneStep(); reacquire each
  // step. Complete asynchronous reads before advancing; use on valid cells
  // only.
  PhysicalPopulationReader MakePhysicalPopulationReader() const;
  // Cell-volume integral of density over valid cells. Collective across all
  // MPI ranks; computed only when requested.
  amrex::Real TotalMass() const;
  // Optional diagnostic on the physical outer level. Begin after InitData;
  // take collectively on completed steps, then continue with an empty window.
  void BeginOpenMass() const;
  OpenMassTotals TakeOpenMass() const;
  int Step() const { return m_step; }
  amrex::Real Time() const { return static_cast<amrex::Real>(m_step) * m_dt; }
  amrex::Real TimeStep() const { return m_dt; }
  // Molecular relaxation time, before local turbulent viscosity.
  amrex::Real RelaxationTime() const { return m_tau; }

private:
  // Drivers check complete coverage before validating the rest of the run.
  // Borrow the same inputs until the constructor consumes the layout.
  friend class SingleLevelDriver;
  friend class FixedHierarchyDriver;
  struct LevelGrid {
    amrex::Geometry const& geometry;
    GridLayout& layout;
    bool const complete_checked;
    LevelGrid(amrex::Geometry const& geometry, GridLayout& layout,
              char const* complete_domain_error = nullptr);
  };
  LBM3D(amrex::Real nu, PhysicsParameters const& physics,
        CaseDefinition&& case_definition, LevelGrid grid);

  // Only the internal refinement adapter may access AA storage and refresh it.
  friend class detail::CoarseFineStateAccess;
  void AdvanceAA(PopulationStepCorrection* correction, bool old_step_even);
  void ValidateInitialFields() const;
  void ValidateSpongeStrength() const;
  // Build the reader for initial validation before publishing the state.
  PhysicalPopulationReader CurrentPhysicalReader() const;
  SpongeForceMask CurrentSpongeForceMask() const;
  void InitWithWorkspace(detail::PopulationStaging* workspace);
  void DefineState(detail::PopulationStaging* workspace);
  // Refill reversed-slot ghosts after a completed even-indexed AA step.
  void FillHaloAfterEvenStep();
  void ApplyNonperiodicBoundaries(bool old_step_even);
  void BuildSpongePatchPlan();
  void BuildAACellGroups();
  void BuildAARegionGroups(int parity, int interior_stream_count);

  InitialCondition m_initial_condition;
  amrex::Geometry m_geometry;
  GridLayout m_grid_layout;
  BoundaryConditions m_boundary;
  amrex::GpuArray<amrex::Real, 3> m_force_impulse{};
  bool m_has_body_force = false;

  bool m_init_started = false;
  bool m_initialized = false;
  int m_step = 0;
  amrex::Real m_dt;
  amrex::Real m_tau;
  RelaxationParameters m_relaxation;
  amrex::Gpu::DeviceVector<amrex::Real> m_sponge_reference;
  EquilibriumSponge m_equilibrium_sponge;
  std::shared_ptr<amrex::MultiFab const> m_sponge_strength;
  DistributionFab m_distribution;
  std::unique_ptr<detail::AAWorkPlan> m_aa_plan;
  amrex::Gpu::DeviceVector<detail::PopulationStencil> m_stencil;

  std::unique_ptr<HaloExchange> m_halo_exchange;
  std::unique_ptr<ChannelWall> m_channel_wall;
  std::unique_ptr<ReflectingBoundary> m_reflecting_boundary;
  std::unique_ptr<OpenBoundary> m_open_boundary;
};

} // namespace lbm3d

#endif
