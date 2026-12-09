#ifndef LBM3D_H_
#define LBM3D_H_

#include <memory>
#include <AMReX_Geometry.H>
#include <AMReX_GpuContainers.H>

#include "CaseDefinition.H"
#include "D3Q19.H"
#include "Distribution.H"
#include "EquilibriumSponge.H"
#include "GridLayout.H"
#include "LegacySpongeProfile.H"

namespace lbm3d {

namespace detail {
struct AAWorkPlan;
} // namespace detail

class CoarseFineBoundary;
class HaloExchange;
class OpenBoundary;
class PhysicalPopulationReader;
class PopulationStepCorrection;
class WallBoundary;

class LBM3D {
public:
  LBM3D(amrex::Real nu, CaseDefinition case_definition,
        amrex::Geometry const& geometry, GridLayout grid_layout,
        SpongeStrengths sponge_strengths = {});
  ~LBM3D();

  // Call collectively on all MPI ranks. Initialize once; construct a new
  // solver after either completion or a failed initialization.
  void InitData();
  // Call collectively on all MPI ranks for each completed AA step. After a
  // failed step, discard this solver because its in-place state may be partial.
  void AdvanceOneStep(PopulationStepCorrection* correction = nullptr);

  // Raw AA storage for reductions; its components are not always physical f_q.
  DistributionFab const& DistributionState() const {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_initialized, "LBM3D must be initialized before reading its state.");
    return m_distribution;
  }
  // The level geometry is read-only to callers.
  amrex::Geometry const& DomainGeometry() const { return m_geometry; }
  // Valid after InitData() until the next AdvanceOneStep(); reacquire each
  // step. Complete asynchronous reads before advancing; use on valid cells
  // only.
  PhysicalPopulationReader MakePhysicalPopulationReader() const;
  // Cell-volume integral of density over valid cells. Collective across all
  // MPI ranks; computed only when requested.
  amrex::Real TotalMass() const;
  int Step() const { return m_step; }
  amrex::Real Time() const { return static_cast<amrex::Real>(m_step) * m_dt; }
  amrex::Real TimeStep() const { return m_dt; }
  amrex::Real RelaxationTime() const { return m_tau; }

private:
  // Fixed refinement owns AA interface writes and must refresh their halo.
  friend class CoarseFineBoundary;
  void AdvanceAA(PopulationStepCorrection* correction, bool old_step_even);
  void ValidateInitialState() const;
  // Build the reader for initial validation before publishing the state.
  PhysicalPopulationReader CurrentPhysicalReader() const;
  void DefineState();
  void InitializeSponge();
  // Refill ghost values after a friend modifies completed AA storage.
  void FillCurrentHalo();
  void BuildSpongePatchPlan();
  void BuildAACellGroups();
  void BuildAARegionGroups(int interior_stream_count);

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
  SpongeStrengths m_legacy_sponge_strengths;
  EquilibriumSponge m_equilibrium_sponge;
  std::shared_ptr<amrex::MultiFab const> m_sponge_strength;
  DistributionFab m_distribution;
  std::unique_ptr<detail::AAWorkPlan> m_aa_plan;
  amrex::Gpu::DeviceVector<amrex::Real> m_weights_device;
  amrex::Gpu::DeviceVector<int> m_cx_device;
  amrex::Gpu::DeviceVector<int> m_cy_device;
  amrex::Gpu::DeviceVector<int> m_cz_device;
  amrex::GpuArray<int, d3q19::ndir> m_opposite{};

  std::unique_ptr<HaloExchange> m_halo_exchange;
  std::unique_ptr<WallBoundary> m_wall_boundary;
  std::unique_ptr<OpenBoundary> m_open_boundary;

  static constexpr int nghost = 1;
};

} // namespace lbm3d

#endif
