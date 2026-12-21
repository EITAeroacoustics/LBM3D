#ifndef LBM3D_INITIAL_STATE_WRITER_H_
#define LBM3D_INITIAL_STATE_WRITER_H_

#include <functional>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_Geometry.H>
#include <AMReX_MFIter.H>

#include "D3Q19.H"
#include "Distribution.H"
#include "Equilibrium.H"
#include "Moments.H"
#include "SpongeForceMask.H"

namespace lbm3d {

// The case supplies rho and velocity at valid cells. The solver converts
// those values to equilibrium populations and encodes the storage format.
class InitialStateWriter {
public:
  InitialStateWriter(DistributionFab& distribution, amrex::Geometry const& geom,
                     amrex::GpuArray<amrex::Real, 3> force_impulse,
                     SpongeForceMask force_mask)
      : m_distribution(distribution), m_geom(geom),
        m_force_impulse(force_impulse), m_force_mask(force_mask) {}
  InitialStateWriter(InitialStateWriter const&) = delete;
  InitialStateWriter& operator=(InitialStateWriter const&) = delete;

  amrex::Geometry const& Geom() const { return m_geom; }
  bool IsFilled() const { return m_filled; }
  int CompletedSteps() const { return m_completed_steps; }
  // A checkpoint supplies all valid AA slots, with no macro conversion.
  template <class Restore> void RestoreRaw(int steps, Restore const& restore) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !m_filled && steps >= 0,
        "Invalid restart step or duplicate initialization");
    m_after_halo = restore(m_distribution);
    AMREX_ALWAYS_ASSERT(steps % 2 == 0 || m_after_halo);
    m_completed_steps = steps;
    m_filled = true;
  }

  // Boundary values that predate coarse-fine restriction must be applied
  // after the normal halo exchange. Only the owning solver calls this hook.
private:
  friend class LBM3D;
  std::function<void()> m_after_halo;

public:
  // macro_at_cell(i,j,k) is GPU callable and returns rho, ux, uy, uz.
  // Fill completes its GPU work before returning, so captured data may expire.
  template <typename MacroAtCell> void Fill(MacroAtCell macro_at_cell) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !m_filled, "InitialStateWriter::Fill must be called exactly once.");
    m_filled = true;
    amrex::GpuArray<amrex::Real, d3q19::ndir> weights{};
    amrex::GpuArray<int, d3q19::ndir> cx{};
    amrex::GpuArray<int, d3q19::ndir> cy{};
    amrex::GpuArray<int, d3q19::ndir> cz{};
    FillStencil(weights, cx, cy, cz);

    for (amrex::MFIter mfi(m_distribution, false); mfi.isValid(); ++mfi) {
      auto const f = m_distribution[mfi].array();
      amrex::Box const& box = mfi.validbox();
      auto const force_impulse = m_force_impulse;
      auto const force_mask = m_force_mask;
      int const local_box = m_distribution.localindex(mfi.index());
      amrex::ParallelFor(
          box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            auto const macro = macro_at_cell(i, j, k);
            auto const impulse =
                force_mask.Active(local_box, i, j, k)
                    ? amrex::GpuArray<amrex::Real, 3>{0.0, 0.0, 0.0}
                    : force_impulse;
            StoreEquilibrium(f, i, j, k,
                             Moments{macro.rho, macro.ux, macro.uy, macro.uz},
                             impulse, weights, cx, cy, cz);
          });
    }
    amrex::Gpu::streamSynchronize();
  }

  // Supply four host-accessible components on the distribution layout with
  // zero ghost cells in every direction. Each FAB is copied contiguously.
  void FillFromMacroField(amrex::MultiFab const& macro_field);

private:
  static void FillStencil(amrex::GpuArray<amrex::Real, d3q19::ndir>& weights,
                          amrex::GpuArray<int, d3q19::ndir>& cx,
                          amrex::GpuArray<int, d3q19::ndir>& cy,
                          amrex::GpuArray<int, d3q19::ndir>& cz) {
    for (int q = 0; q < d3q19::ndir; ++q) {
      weights[q] = amrex::Real(d3q19::weight_numerators[q]) /
                   amrex::Real(d3q19::weight_denominator);
      cx[q] = d3q19::cx[q];
      cy[q] = d3q19::cy[q];
      cz[q] = d3q19::cz[q];
    }
  }

  AMREX_GPU_DEVICE AMREX_FORCE_INLINE static void
  StoreEquilibrium(amrex::Array4<Population> const& f, int i, int j, int k,
                   Moments const& macro,
                   amrex::GpuArray<amrex::Real, 3> const& force_impulse,
                   amrex::GpuArray<amrex::Real, d3q19::ndir> const& weights,
                   amrex::GpuArray<int, d3q19::ndir> const& cx,
                   amrex::GpuArray<int, d3q19::ndir> const& cy,
                   amrex::GpuArray<int, d3q19::ndir> const& cz) noexcept {
    amrex::Real const half_inverse_rho = amrex::Real(0.5) / macro.rho;
    amrex::Real const raw_ux = macro.ux - force_impulse[0] * half_inverse_rho;
    amrex::Real const raw_uy = macro.uy - force_impulse[1] * half_inverse_rho;
    amrex::Real const raw_uz = macro.uz - force_impulse[2] * half_inverse_rho;
    for (int q = 0; q < d3q19::ndir; ++q) {
      amrex::Real const equilibrium = lbm3d::Equilibrium(
          weights[q], cx[q], cy[q], cz[q], macro.rho, raw_ux, raw_uy, raw_uz);
      f(i, j, k, q) = EncodePopulation(equilibrium, weights[q]);
    }
  }

  DistributionFab& m_distribution;
  amrex::Geometry const& m_geom;
  amrex::GpuArray<amrex::Real, 3> m_force_impulse;
  SpongeForceMask m_force_mask;
  int m_completed_steps = 0;
  bool m_filled = false;
};

} // namespace lbm3d

#endif
