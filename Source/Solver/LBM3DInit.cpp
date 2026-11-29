#include "LBM3D.H"

#include "HaloExchange.H"

#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_Periodicity.H>
#include <AMReX_Print.H>

#include <D3Q19.H>
#include <Equilibrium.H>

#include <array>

using namespace amrex;

namespace lbm3d {

void LBM3D::InitData() {
  // Fixed D3Q19 data is uploaded once before level-zero initialization.
  std::array<Real, ndir> weights{};
  for (int q = 0; q < ndir; ++q) {
    weights[q] = Real(lbm3d::d3q19::weight_numerators[q]) / Real(36.0);
    m_opposite[q] = lbm3d::d3q19::opposite[q];
  }
  m_weights_device.resize(ndir);
  m_cx_device.resize(ndir);
  m_cy_device.resize(ndir);
  m_cz_device.resize(ndir);
  Gpu::copy(Gpu::hostToDevice, weights.begin(), weights.end(),
            m_weights_device.begin());
  Gpu::copy(Gpu::hostToDevice, lbm3d::d3q19::cx.begin(),
            lbm3d::d3q19::cx.end(), m_cx_device.begin());
  Gpu::copy(Gpu::hostToDevice, lbm3d::d3q19::cy.begin(),
            lbm3d::d3q19::cy.end(), m_cy_device.begin());
  Gpu::copy(Gpu::hostToDevice, lbm3d::d3q19::cz.begin(),
            lbm3d::d3q19::cz.end(), m_cz_device.begin());

  MakeNewGrids(0.0);
}

void LBM3D::MakeNewLevelFromScratch(int lev, Real, const BoxArray &ba,
                                     const DistributionMapping &dm) {
  m_distribution.define(ba, dm, ndir, nghost);
  m_macro_state.define(ba, dm, nmac, 0);
  amrex::Print() << "LBM_STORAGE mode=aa f_ncomp=" << m_distribution.nComp()
                 << " f_ngrow=" << m_distribution.nGrow()
                 << " macro_ncomp=" << m_macro_state.nComp()
                 << " macro_ngrow=" << m_macro_state.nGrow() << '\n';
  // The current AA route wraps every domain direction. HaloExchange only
  // consumes this index-space topology; it does not choose boundary physics.
  m_halo_exchange = std::make_unique<HaloExchange>(
      m_distribution, Periodicity(Geom(lev).Domain().size()));
  m_problem_init(m_macro_state, Geom(lev));

  InitEquilibrium();
}

void LBM3D::InitEquilibrium() {

  // Device-accessible stencil data
  auto const *wi_d = m_weights_device.data();
  auto const *cx_d = m_cx_device.data();
  auto const *cy_d = m_cy_device.data();
  auto const *cz_d = m_cz_device.data();
  for (MFIter mfi(m_distribution, false); mfi.isValid(); ++mfi) {

    // AA reads valid cells initially; the halo fills ghosts after even steps.
    const Box &bx = mfi.validbox();

    auto const rho = m_macro_state[mfi].const_array(0);
    auto const ux = m_macro_state[mfi].const_array(1);
    auto const uy = m_macro_state[mfi].const_array(2);
    auto const uz = m_macro_state[mfi].const_array(3);

    auto const f = m_distribution[mfi].array();
    amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j,
                                                int k) noexcept {
      Real const r = rho(i, j, k);
      Real u0 = ux(i, j, k);
      Real v0 = uy(i, j, k);
      Real w0 = uz(i, j, k);
      for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
        Real const equilibrium = lbm3d::Equilibrium(
            wi_d[q], cx_d[q], cy_d[q], cz_d[q], r, u0, v0, w0);
        f(i, j, k, q) = equilibrium;
      }
    });
  }
}

} // namespace lbm3d
