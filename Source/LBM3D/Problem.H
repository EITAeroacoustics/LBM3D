#ifndef LBM3D_PROBLEM_H_
#define LBM3D_PROBLEM_H_

#include <AMReX_GpuLaunch.H>
#include <AMReX_Geometry.H>
#include <AMReX_MFIter.H>

#include "BodyForce.H"
#include "D3Q19.H"
#include "Distribution.H"
#include "Equilibrium.H"

#include <array>
#include <functional>

namespace lbm3d {

// The case supplies rho and velocity at valid cells. The solver converts
// those values to equilibrium populations and encodes the storage format.
class InitialStateWriter {
public:
  InitialStateWriter(DistributionFab& distribution, amrex::Geometry const& geom,
                     amrex::GpuArray<amrex::Real, 3> force_impulse)
      : m_distribution(distribution), m_geom(geom),
        m_force_impulse(force_impulse) {}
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
      auto const force_impulse = m_force_impulse;
      amrex::ParallelFor(
          box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            auto const macro = macro_at_cell(i, j, k);
            amrex::Real const half_inverse_rho = amrex::Real(0.5) / macro.rho;
            amrex::Real const raw_ux =
                macro.ux - force_impulse[0] * half_inverse_rho;
            amrex::Real const raw_uy =
                macro.uy - force_impulse[1] * half_inverse_rho;
            amrex::Real const raw_uz =
                macro.uz - force_impulse[2] * half_inverse_rho;
            for (int q = 0; q < d3q19::ndir; ++q) {
              amrex::Real const equilibrium =
                  lbm3d::Equilibrium(weights[q], cx[q], cy[q], cz[q], macro.rho,
                                     raw_ux, raw_uy, raw_uz);
              f(i, j, k, q) = EncodePopulation(equilibrium, weights[q]);
            }
          });
    }
  }

private:
  DistributionFab& m_distribution;
  amrex::Geometry const& m_geom;
  amrex::GpuArray<amrex::Real, 3> m_force_impulse;
  bool m_filled = false;
};

// Host callback chooses the case's GPU callable initial macro field.
using ProblemInit = std::function<void(InitialStateWriter&)>;

// Periodicity is paired across an axis. A wall is stationary half-way
// bounce-back at either physical face.
enum class BoundaryCondition { Periodic, NoSlipWall };

struct BoundaryConditions {
  std::array<BoundaryCondition, 3> lo{BoundaryCondition::Periodic,
                                      BoundaryCondition::Periodic,
                                      BoundaryCondition::Periodic};
  std::array<BoundaryCondition, 3> hi{BoundaryCondition::Periodic,
                                      BoundaryCondition::Periodic,
                                      BoundaryCondition::Periodic};
};

struct Problem {
  ProblemInit initialize;
  BoundaryConditions boundary;
  BodyForce body_force;
};

} // namespace lbm3d

#endif
