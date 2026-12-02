#ifndef LBM3D_H_
#define LBM3D_H_

#include <memory>
#include <optional>

#include <AMReX_AmrMesh.H>
#include <AMReX_GpuContainers.H>

#include "D3Q19.H"
#include "Distribution.H"
#include "GridLayout.H"
#include "PhysicalPopulations.H"
#include "CaseDefinition.H"

namespace lbm3d {

class HaloExchange;
class WallBoundary;
class OpenBoundary;
class PopulationStepCorrection;

class LBM3D : private amrex::AmrMesh {
public:
  LBM3D(amrex::Real nu, CaseDefinition case_definition,
        amrex::Geometry const& geometry, amrex::AmrInfo const& mesh_info,
        std::optional<GridLayout> grid_layout = std::nullopt);
  ~LBM3D() override;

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
  // The single-level domain geometry is read-only to callers.
  amrex::Geometry const& DomainGeometry() const {
    return amrex::AmrMesh::Geom(0);
  }
  // Valid after InitData() until the next AdvanceOneStep(); reacquire each
  // step. Complete asynchronous reads before advancing; use on valid cells
  // only.
  PhysicalPopulationReader MakePhysicalPopulationReader() const;
  // Collective across all MPI ranks; computed only when requested.
  amrex::Real TotalMass() const;
  int Step() const { return m_step; }
  amrex::Real Time() const { return m_time; }
  amrex::Real TimeStep() const { return m_dt; }
  amrex::Real RelaxationTime() const { return m_tau; }

private:
  void AdvanceAA(PopulationStepCorrection* correction);
  void ValidateInitialState() const;
  void PostProcessBaseGrids(amrex::BoxArray& boxes) const override;

  // AmrMesh creates the level-zero grids and calls this initializer.
  void MakeNewLevelFromScratch(int lev, amrex::Real time,
                               amrex::BoxArray const& ba,
                               amrex::DistributionMapping const& dm) override;

  InitialCondition m_initial_condition;
  std::optional<GridLayout> m_grid_layout;
  BoundaryConditions m_boundary;
  amrex::GpuArray<amrex::Real, 3> m_force_impulse{};
  bool m_has_body_force = false;

  bool m_initialized = false;
  int m_step = 0;
  amrex::Real m_time = 0.0;
  amrex::Real m_dt;
  amrex::Real m_tau;
  DistributionFab m_distribution;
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
