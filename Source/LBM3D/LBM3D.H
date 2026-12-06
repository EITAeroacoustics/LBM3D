#ifndef LBM3D_H_
#define LBM3D_H_

#include <array>
#include <memory>
#include <optional>
#include <vector>

#include <AMReX_AmrMesh.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuContainers.H>

#include "CaseDefinition.H"
#include "D3Q19.H"
#include "Distribution.H"
#include "GridLayout.H"

namespace lbm3d {

namespace detail {

inline constexpr int aa_group_size = 128;

// One GPU thread group in a local FAB. Full-box and Halo dependency groups
// are constructed once for the active AA path.
struct AACellGroup {
  int local_box;
  int first_cell;
  int cell_count;
  int lo_x;
  int lo_y;
  int lo_z;
  int nx;
  int ny;
};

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
        amrex::Geometry const& geometry, amrex::AmrInfo const& mesh_info,
        std::optional<GridLayout> grid_layout = std::nullopt);
  ~LBM3D();

  // Call collectively on all MPI ranks. Initialize once; construct a new
  // solver for another run.
  void InitData();
  // Call collectively on all MPI ranks for each completed AA step.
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
  // Collective across all MPI ranks; computed only when requested.
  amrex::Real TotalMass() const;
  int Step() const { return m_step; }
  amrex::Real Time() const { return static_cast<amrex::Real>(m_step) * m_dt; }
  amrex::Real TimeStep() const { return m_dt; }
  amrex::Real RelaxationTime() const { return m_tau; }

private:
  friend class CoarseFineBoundary;
  void AdvanceAA(PopulationStepCorrection* correction, bool old_step_even);
  void ValidateInitialState() const;
  void DefineState();
  // Refill ghost values after a friend modifies completed AA storage.
  void FillCurrentHalo();
  void BuildAACellGroups();
  void BuildAARegionGroups(int interior_stream_count);

  InitialCondition m_initial_condition;
  amrex::Geometry m_geometry;
  amrex::AmrInfo m_mesh_info;
  std::optional<GridLayout> m_grid_layout;
  BoundaryConditions m_boundary;
  amrex::GpuArray<amrex::Real, 3> m_force_impulse{};
  bool m_has_body_force = false;

  bool m_initialized = false;
  int m_step = 0;
  amrex::Real m_dt;
  amrex::Real m_tau;
  DistributionFab m_distribution;
  amrex::Gpu::DeviceVector<detail::AACellGroup> m_aa_cell_groups;
  bool m_aa_groups_built = false;
  std::array<amrex::Gpu::DeviceVector<detail::AACellGroup>, 2>
      m_aa_remote_groups;
  std::array<std::vector<amrex::Gpu::DeviceVector<detail::AACellGroup>>, 2>
      m_aa_after_groups;
  bool m_aa_region_groups_built = false;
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
