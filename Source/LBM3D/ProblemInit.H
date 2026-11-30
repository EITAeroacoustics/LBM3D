#ifndef LBM3D_PROBLEM_INIT_H_
#define LBM3D_PROBLEM_INIT_H_

#include <AMReX_GpuLaunch.H>
#include <AMReX_Geometry.H>
#include <AMReX_MFIter.H>

#include "D3Q19.H"
#include "Distribution.H"
#include "Equilibrium.H"

#include <functional>

namespace lbm3d {

// The case supplies only rho and velocity at each valid cell. Population
// equilibrium and storage encoding remain owned by the solver.
class InitialStateWriter {
public:
  InitialStateWriter(DistributionFab& distribution, amrex::Geometry const& geom)
      : m_distribution(distribution), m_geom(geom) {}
  InitialStateWriter(InitialStateWriter const&) = delete;
  InitialStateWriter& operator=(InitialStateWriter const&) = delete;

  amrex::Geometry const& Geom() const { return m_geom; }
  bool IsFilled() const { return m_filled; }

  // macro_at_cell(i,j,k) is GPU callable and returns rho, ux, uy, uz.
  template <typename MacroAtCell> void Fill(MacroAtCell macro_at_cell) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !m_filled, "InitialStateWriter::Fill must be called exactly once.");
    m_filled = true;
    amrex::GpuArray<amrex::Real, d3q19::ndir> weights{};
    amrex::GpuArray<int, d3q19::ndir> cx{};
    amrex::GpuArray<int, d3q19::ndir> cy{};
    amrex::GpuArray<int, d3q19::ndir> cz{};
    for (int q = 0; q < d3q19::ndir; ++q) {
      weights[q] = amrex::Real(d3q19::weight_numerators[q]) / amrex::Real(36.0);
      cx[q] = d3q19::cx[q];
      cy[q] = d3q19::cy[q];
      cz[q] = d3q19::cz[q];
    }

    for (amrex::MFIter mfi(m_distribution, false); mfi.isValid(); ++mfi) {
      auto const f = m_distribution[mfi].array();
      amrex::Box const& box = mfi.validbox();
      amrex::ParallelFor(
          box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            auto const macro = macro_at_cell(i, j, k);
            for (int q = 0; q < d3q19::ndir; ++q) {
              amrex::Real const equilibrium =
                  lbm3d::Equilibrium(weights[q], cx[q], cy[q], cz[q], macro.rho,
                                     macro.ux, macro.uy, macro.uz);
              f(i, j, k, q) = EncodePopulation(equilibrium, weights[q]);
            }
          });
    }
  }

private:
  DistributionFab& m_distribution;
  amrex::Geometry const& m_geom;
  bool m_filled = false;
};

using ProblemInit = std::function<void(InitialStateWriter&)>;

} // namespace lbm3d

#endif
