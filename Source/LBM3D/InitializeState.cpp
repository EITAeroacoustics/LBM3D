#include "LBM3D.H"

#include "HaloExchange.H"

#include <AMReX_Gpu.H>
#include <AMReX_Periodicity.H>
#include <AMReX_Print.H>

#include <D3Q19.H>

#include <array>

using namespace amrex;

namespace lbm3d {

void LBM3D::InitData() {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !m_initialized,
      "LBM3D is already initialized; construct a new Driver for another run.");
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
  Gpu::copy(Gpu::hostToDevice, lbm3d::d3q19::cx.begin(), lbm3d::d3q19::cx.end(),
            m_cx_device.begin());
  Gpu::copy(Gpu::hostToDevice, lbm3d::d3q19::cy.begin(), lbm3d::d3q19::cy.end(),
            m_cy_device.begin());
  Gpu::copy(Gpu::hostToDevice, lbm3d::d3q19::cz.begin(), lbm3d::d3q19::cz.end(),
            m_cz_device.begin());

  MakeNewGrids(0.0);
  m_initialized = true;
}

void LBM3D::MakeNewLevelFromScratch(int lev, Real, const BoxArray& ba,
                                    const DistributionMapping& dm) {
  m_distribution.define(ba, dm, ndir, nghost);
  amrex::Print() << "LBM_STORAGE mode=aa f_ncomp=" << m_distribution.nComp()
                 << " f_ngrow=" << m_distribution.nGrow()
                 << " f_bytes=" << sizeof(Population)
                 << " f_representation=" << populationRepresentation
                 << " macro_ncomp=0 macro_ngrow=0\n";
  switch (m_boundary) {
  case BoundaryCondition::Periodic:
    m_halo_exchange = std::make_unique<HaloExchange>(
        m_distribution, Periodicity(Geom(lev).Domain().size()));
    break;
  }
  InitialStateWriter writer(m_distribution, Geom(lev));
  m_problem_init(writer);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(writer.IsFilled(),
                                   "Problem initialization must call "
                                   "InitialStateWriter::Fill exactly once.");
}

} // namespace lbm3d
