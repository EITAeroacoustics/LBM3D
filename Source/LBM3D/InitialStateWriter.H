#ifndef LBM3D_INITIAL_STATE_WRITER_H_
#define LBM3D_INITIAL_STATE_WRITER_H_

#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_Gpu.H>
#include <AMReX_Geometry.H>
#include <AMReX_MFIter.H>

#include "D3Q19.H"
#include "Distribution.H"
#include "Equilibrium.H"
#include "Moments.H"

namespace lbm3d {

// The case supplies rho and velocity at valid cells. The solver converts
// those values to equilibrium populations and encodes the storage format.
class InitialStateWriter {
public:
  InitialStateWriter(DistributionFab& distribution, amrex::Geometry const& geom,
                     amrex::GpuArray<amrex::Real, 3> force_impulse)
      : m_distribution(&distribution), m_geom(geom),
        m_force_impulse(force_impulse) {}
  InitialStateWriter(amrex::MultiFab& macro_field, amrex::Geometry const& geom)
      : m_macro_field(&macro_field), m_geom(geom) {}
  InitialStateWriter(InitialStateWriter const&) = delete;
  InitialStateWriter& operator=(InitialStateWriter const&) = delete;

  amrex::Geometry const& Geom() const { return m_geom; }
  bool IsFilled() const { return m_filled; }
  amrex::BoxArray const& GridBoxes() const {
    return m_distribution ? m_distribution->boxArray()
                          : m_macro_field->boxArray();
  }
  amrex::DistributionMapping const& GridMapping() const {
    return m_distribution ? m_distribution->DistributionMap()
                          : m_macro_field->DistributionMap();
  }

  // macro_at_cell(i,j,k) is GPU callable and returns rho, ux, uy, uz.
  template <typename MacroAtCell> void Fill(MacroAtCell macro_at_cell) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !m_filled, "InitialStateWriter::Fill must be called exactly once.");
    m_filled = true;
    if (m_macro_field) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          m_macro_field->nComp() == 4 && m_macro_field->nGrow() == 0,
          "Initial macro field requires four components and no ghost cells.");
      for (amrex::MFIter mfi(*m_macro_field, false); mfi.isValid(); ++mfi) {
        auto const field = (*m_macro_field)[mfi].array();
        amrex::ParallelFor(mfi.validbox(),
                           [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                             auto const macro = macro_at_cell(i, j, k);
                             field(i, j, k, 0) = macro.rho;
                             field(i, j, k, 1) = macro.ux;
                             field(i, j, k, 2) = macro.uy;
                             field(i, j, k, 3) = macro.uz;
                           });
      }
      return;
    }
    amrex::GpuArray<amrex::Real, d3q19::ndir> weights{};
    amrex::GpuArray<int, d3q19::ndir> cx{};
    amrex::GpuArray<int, d3q19::ndir> cy{};
    amrex::GpuArray<int, d3q19::ndir> cz{};
    FillStencil(weights, cx, cy, cz);

    for (amrex::MFIter mfi(*m_distribution, false); mfi.isValid(); ++mfi) {
      auto const f = (*m_distribution)[mfi].array();
      amrex::Box const& box = mfi.validbox();
      auto const force_impulse = m_force_impulse;
      amrex::ParallelFor(
          box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            auto const macro = macro_at_cell(i, j, k);
            StoreEquilibrium(f, i, j, k,
                             Moments{macro.rho, macro.ux, macro.uy, macro.uz},
                             force_impulse, weights, cx, cy, cz);
          });
    }
  }

  // Convert a VisMF-loaded, host-resident macro field one box at a time.
  void FillFromMacroField(amrex::MultiFab const& macro_field) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !m_filled && m_distribution && macro_field.nComp() == 4 &&
            macro_field.nGrow() == 0 &&
            macro_field.boxArray() == m_distribution->boxArray() &&
            macro_field.DistributionMap() == m_distribution->DistributionMap(),
        "Initial macro field layout must match the distribution layout.");
    m_filled = true;
    amrex::GpuArray<amrex::Real, d3q19::ndir> weights{};
    amrex::GpuArray<int, d3q19::ndir> cx{};
    amrex::GpuArray<int, d3q19::ndir> cy{};
    amrex::GpuArray<int, d3q19::ndir> cz{};
    FillStencil(weights, cx, cy, cz);
    amrex::Gpu::DeviceVector<amrex::Real> device_macro;
    for (amrex::MFIter mfi(*m_distribution, false); mfi.isValid(); ++mfi) {
      auto const& host_fab = macro_field[mfi];
      amrex::Box const& box = mfi.validbox();
      auto const points = box.numPts();
      device_macro.resize(4 * points);
      amrex::Gpu::copy(amrex::Gpu::hostToDevice, host_fab.dataPtr(),
                       host_fab.dataPtr() + 4 * points, device_macro.begin());
      auto const* values = device_macro.data();
      auto const f = (*m_distribution)[mfi].array();
      auto const lo = box.smallEnd();
      int const nx = box.length(0);
      int const ny = box.length(1);
      auto const force_impulse = m_force_impulse;
      amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j,
                                                   int k) noexcept {
        auto const index = (i - lo[0]) + nx * ((j - lo[1]) + ny * (k - lo[2]));
        Moments const macro{values[index], values[points + index],
                            values[2 * points + index],
                            values[3 * points + index]};
        StoreEquilibrium(f, i, j, k, macro, force_impulse, weights, cx, cy, cz);
      });
      amrex::Gpu::streamSynchronize();
    }
  }

private:
  static void FillStencil(amrex::GpuArray<amrex::Real, d3q19::ndir>& weights,
                          amrex::GpuArray<int, d3q19::ndir>& cx,
                          amrex::GpuArray<int, d3q19::ndir>& cy,
                          amrex::GpuArray<int, d3q19::ndir>& cz) {
    for (int q = 0; q < d3q19::ndir; ++q) {
      weights[q] = amrex::Real(d3q19::weight_numerators[q]) / amrex::Real(36.0);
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

  DistributionFab* m_distribution = nullptr;
  amrex::MultiFab* m_macro_field = nullptr;
  amrex::Geometry const& m_geom;
  amrex::GpuArray<amrex::Real, 3> m_force_impulse;
  bool m_filled = false;
};

} // namespace lbm3d

#endif
