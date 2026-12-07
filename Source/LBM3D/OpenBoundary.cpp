#include "OpenBoundary.H"
#include "PhysicalPopulations.H"

#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>

#include <cmath>

using namespace amrex;

namespace lbm3d {

namespace {

// T24 exercised this candidate in short runs (see
// Benchmarks/Sphere3D/open_boundary_sponge_evidence_20261203.json).
// TODO(verify): Calibrate it against boundary reflections and converged
// sphere loads before accepting an open-boundary sphere result.
constexpr amrex::Real candidate_sponge_maximum_strength = 0.15;

} // namespace

OpenBoundary::OpenBoundary(DistributionFab& distribution, Box const& domain,
                           BoundaryConditions const& boundary)
    : m_distribution(distribution), m_lo_faces(distribution.local_size()),
      m_hi_faces(distribution.local_size()),
      m_inlet_velocity{boundary.inlet_velocity[0], boundary.inlet_velocity[1],
                       boundary.inlet_velocity[2]},
      m_outlet_density(boundary.outlet_density) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      domain.length(0) >= 2,
      "x-open inlet and outlet require distinct boundary cells along x.");
  m_sponge.lo_x = domain.smallEnd(0);
  m_sponge.hi_x = domain.bigEnd(0);
  m_sponge.inlet_width = boundary.inlet_sponge_width_cells;
  m_sponge.outlet_width = boundary.outlet_sponge_width_cells;
  m_sponge.maximum_strength = candidate_sponge_maximum_strength;
  m_sponge.reference_density = boundary.outlet_density;
  m_sponge.reference_velocity = m_inlet_velocity;
  Box lo_face = domain;
  lo_face.setBig(0, domain.smallEnd(0));
  Box hi_face = domain;
  hi_face.setSmall(0, domain.bigEnd(0));
  for (MFIter mfi(distribution, false); mfi.isValid(); ++mfi) {
    int const local_box = distribution.localindex(mfi.index());
    m_lo_faces[local_box] = distribution.boxArray()[mfi.index()] & lo_face;
    m_hi_faces[local_box] = distribution.boxArray()[mfi.index()] & hi_face;
    m_has_local_face |=
        m_lo_faces[local_box].ok() || m_hi_faces[local_box].ok();
  }
  for (int q = 0; q < d3q19::ndir; ++q) {
    m_weights[q] =
        Real(d3q19::weight_numerators[q]) / Real(d3q19::weight_denominator);
    m_cx[q] = d3q19::cx[q];
    m_cy[q] = d3q19::cy[q];
    m_cz[q] = d3q19::cz[q];
    m_opposite[q] = d3q19::opposite[q];
  }
}

void OpenBoundary::Apply(bool old_step_even,
                         PhysicalPopulationReader new_physical) {
  if (!m_has_local_face) {
    return;
  }
  auto const inlet_velocity = m_inlet_velocity;
  Real const outlet_density = m_outlet_density;
  auto const weights = m_weights;
  auto const cx = m_cx;
  auto const cy = m_cy;
  auto const cz = m_cz;
  auto const opposite = m_opposite;

  for (MFIter mfi(m_distribution, false); mfi.isValid(); ++mfi) {
    int const local_box = m_distribution.localindex(mfi.index());
    auto const state = m_distribution[mfi].array();
    auto const stored = m_distribution[mfi].const_array();
    for (int side = 0; side < 2; ++side) {
      Box const& face =
          side == 0 ? m_lo_faces[local_box] : m_hi_faces[local_box];
      if (!face.ok()) {
        continue;
      }
      int const normal = side == 0 ? 1 : -1;
      ParallelFor(face, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        Real values[d3q19::ndir];
        Real known_mass = 0.0;
        Real opposite_mass = 0.0;
        for (int q = 0; q < d3q19::ndir; ++q) {
          if (cx[q] * normal <= 0) {
            values[q] = new_physical.Read(stored, i, j, k, q);
            known_mass += values[q];
          }
        }
        for (int q = 0; q < d3q19::ndir; ++q) {
          if (cx[q] * normal > 0) {
            opposite_mass += values[opposite[q]];
          }
        }
        Real const sum = known_mass + opposite_mass;
        Real rho = outlet_density;
        Real ux = normal * (Real(1.0) - sum / rho);
        if (side == 0) {
          // Known populations give S = rho(1-ux). Prescribing the incoming
          // characteristic ux + cs(rho/rho0-1) = u_in gives this positive
          // quadratic root. The inlet velocity is a far-field reference.
          constexpr Real sound_speed = Real(0.5773502691896257645);
          Real const linear = Real(1.0) - inlet_velocity[0] - sound_speed;
          Real const quadratic = sound_speed / outlet_density;
          rho = Real(2.0) * sum /
                (linear +
                 std::sqrt(linear * linear + Real(4.0) * quadratic * sum));
          ux = inlet_velocity[0] -
               sound_speed * (rho / outlet_density - Real(1.0));
        }
        Real const uy = inlet_velocity[1];
        Real const uz = inlet_velocity[2];
        Real momentum_y = 0.0;
        Real momentum_z = 0.0;
        for (int q = 0; q < d3q19::ndir; ++q) {
          if (cx[q] * normal > 0) {
            values[q] = values[opposite[q]] +
                        Real(6.0) * weights[q] * rho *
                            (cx[q] * ux + cy[q] * uy + cz[q] * uz);
          }
          momentum_y += cy[q] * values[q];
          momentum_z += cz[q] * values[q];
        }
        Real const correction_y = Real(0.5) * (rho * uy - momentum_y);
        Real const correction_z = Real(0.5) * (rho * uz - momentum_z);
        for (int q = 0; q < d3q19::ndir; ++q) {
          if (cx[q] * normal > 0) {
            values[q] += cy[q] * correction_y + cz[q] * correction_z;
            int const si = old_step_even ? i - cx[q] : i;
            int const sj = old_step_even ? j - cy[q] : j;
            int const sk = old_step_even ? k - cz[q] : k;
            int const slot = old_step_even ? opposite[q] : q;
            state(si, sj, sk, slot) = EncodePopulation(values[q], weights[q]);
          }
        }
      });
    }
  }
  Gpu::streamSynchronize();
}

} // namespace lbm3d
