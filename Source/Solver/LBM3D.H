#ifndef LBM3D_H_
#define LBM3D_H_

#include <memory>

#include <AMReX_AmrMesh.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>

#include "ProblemInit.H"

namespace lbm3d {

class HaloExchange;

class LBM3D : public amrex::AmrMesh {
public:
  explicit LBM3D(ProblemInit problem_init);
  ~LBM3D() override;

  void InitData();
  void AdvanceOneStep();

  amrex::MultiFab const& MacroState() const { return m_macro_state; }
  amrex::MultiFab const& DistributionState() const { return m_distribution; }
  bool IsAAFlipped() const { return (m_step % 2) != 0; }
  int Step() const { return m_step; }
  amrex::Real Time() const { return m_time; }
  amrex::Real TimeStep() const { return m_dt; }

  // NVCC extended device lambdas require public enclosing member functions.
  void AdvanceAA();
  void InitEquilibrium();

private:
  // AmrMesh creates the level-zero grids and calls this initializer.
  void MakeNewLevelFromScratch(int lev, amrex::Real time,
                               amrex::BoxArray const& ba,
                               amrex::DistributionMapping const& dm) override;

  ProblemInit m_problem_init;

  int m_step = 0;
  amrex::Real m_time = 0.0;
  amrex::Real m_dt;
  amrex::Real m_tau;
  amrex::MultiFab m_distribution;
  amrex::MultiFab m_macro_state;
  static constexpr int ndir = 19;
  amrex::Gpu::DeviceVector<amrex::Real> m_weights_device;
  amrex::Gpu::DeviceVector<int> m_cx_device;
  amrex::Gpu::DeviceVector<int> m_cy_device;
  amrex::Gpu::DeviceVector<int> m_cz_device;
  amrex::GpuArray<int, 19> m_opposite{};

  std::unique_ptr<HaloExchange> m_halo_exchange;

  static constexpr int nmac = 4;
  static constexpr int nghost = 1;
};

} // namespace lbm3d

#endif
