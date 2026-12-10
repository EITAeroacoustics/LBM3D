#include "OpenBoundary.H"
#include "Equilibrium.H"
#include "PhysicalPopulations.H"

#include <AMReX_BoxList.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>

#include <cmath>

using namespace amrex;

namespace lbm3d {

OpenBoundary::OpenBoundary(DistributionFab& distribution, Box const& domain,
                           BoundaryConditions const& boundary)
    : m_distribution(distribution), m_face_interiors(distribution.local_size()),
      m_intersections(distribution.local_size()),
      m_outlet_density(boundary.outlet_density) {
  for (int axis = 0; axis < 3; ++axis) {
    m_domain_lo[axis] = domain.smallEnd(axis);
    m_domain_hi[axis] = domain.bigEnd(axis);
    m_inlet_velocity[axis] = boundary.inlet_velocity[axis];
    m_open_faces[2 * axis] =
        boundary.lo[axis] == BoundaryCondition::VelocityInlet ||
        boundary.lo[axis] == BoundaryCondition::FarField;
    m_open_faces[2 * axis + 1] =
        boundary.hi[axis] == BoundaryCondition::PressureOutlet ||
        boundary.hi[axis] == BoundaryCondition::FarField;
    if (m_open_faces[2 * axis] || m_open_faces[2 * axis + 1]) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          domain.length(axis) >= (axis == 0 ? 2 : 3),
          axis == 0
              ? "x-open inlet and outlet require distinct boundary cells along "
                "x."
              : "Far-field side faces need at least three cells along their "
                "normal axis.");
    }
  }
  for (MFIter mfi(distribution, false); mfi.isValid(); ++mfi) {
    int const local_box = distribution.localindex(mfi.index());
    Box const& fab_box = distribution.boxArray()[mfi.index()];
    std::array<Box, 6> faces;
    BoxList intersections;
    for (int face_id = 0; face_id < 6; ++face_id) {
      if (!m_open_faces[face_id]) {
        continue;
      }
      int const axis = face_id / 2;
      Box face = domain;
      if (face_id % 2 == 0) {
        face.setBig(axis, domain.smallEnd(axis));
      } else {
        face.setSmall(axis, domain.bigEnd(axis));
      }
      faces[face_id] = face & fab_box;
      if (faces[face_id].ok()) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            fab_box.length(axis) >= 2,
            "Open-boundary face FAB needs at least two cells along its normal; "
            "increase the blocking factor or grid size.");
        m_has_local_face = true;
      }
    }
    for (int first = 0; first < 6; ++first) {
      if (!faces[first].ok()) {
        continue;
      }
      Box interior = faces[first];
      for (int other = 0; other < 6; ++other) {
        if (other == first || !m_open_faces[other] || other / 2 == first / 2) {
          continue;
        }
        int const other_axis = other / 2;
        if (other % 2 == 0) {
          int const inner_limit = domain.smallEnd(other_axis) + 1;
          if (interior.smallEnd(other_axis) < inner_limit) {
            interior.setSmall(other_axis, inner_limit);
          }
        } else {
          int const inner_limit = domain.bigEnd(other_axis) - 1;
          if (interior.bigEnd(other_axis) > inner_limit) {
            interior.setBig(other_axis, inner_limit);
          }
        }
        if (other > first && faces[other].ok()) {
          Box const edge = faces[first] & faces[other];
          if (edge.ok()) {
            intersections.push_back(edge);
          }
        }
      }
      m_face_interiors[local_box][first] = interior;
    }
    for (Box const& edge : removeOverlap(intersections)) {
      m_intersections[local_box].push_back(edge);
    }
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
  auto const far_velocity = m_inlet_velocity;
  Real const far_density = m_outlet_density;
  auto const weights = m_weights;
  auto const cx = m_cx;
  auto const cy = m_cy;
  auto const cz = m_cz;
  auto const opposite = m_opposite;
  auto const domain_lo = m_domain_lo;
  auto const domain_hi = m_domain_hi;
  auto const open_faces = m_open_faces;

  for (MFIter mfi(m_distribution, false); mfi.isValid(); ++mfi) {
    int const local_box = m_distribution.localindex(mfi.index());
    auto const state = m_distribution[mfi].array();
    auto const stored = m_distribution[mfi].const_array();
    for (int face_id = 0; face_id < 6; ++face_id) {
      Box const& face = m_face_interiors[local_box][face_id];
      if (!face.ok()) {
        continue;
      }
      int const axis = face_id / 2;
      int const inward = face_id % 2 == 0 ? 1 : -1;
      bool const far_field = axis != 0;
      ParallelFor(face, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        if (face_id == 1) {
          // Fix density and carry velocity from the adjacent fluid cell.
          // Full equilibrium reconstruction damps outlet kinetic modes.
          Moments const inner =
              new_physical.ReadMoments(stored, local_box, i - 1, j, k);
          for (int q = 0; q < d3q19::ndir; ++q) {
            Real const population =
                Equilibrium(weights[q], cx[q], cy[q], cz[q], far_density,
                            inner.ux, inner.uy, inner.uz);
            int const si = old_step_even ? i - cx[q] : i;
            int const sj = old_step_even ? j - cy[q] : j;
            int const sk = old_step_even ? k - cz[q] : k;
            int const slot = old_step_even ? opposite[q] : q;
            state(si, sj, sk, slot) = EncodePopulation(population, weights[q]);
          }
          return;
        }
        if (far_field) {
          for (int q = 0; q < d3q19::ndir; ++q) {
            int const normal_direction = axis == 1 ? cy[q] : cz[q];
            if (normal_direction * inward <= 0) {
              continue;
            }
            Real const population =
                Equilibrium(weights[q], cx[q], cy[q], cz[q], far_density,
                            far_velocity[0], far_velocity[1], far_velocity[2]);
            int const si = old_step_even ? i - cx[q] : i;
            int const sj = old_step_even ? j - cy[q] : j;
            int const sk = old_step_even ? k - cz[q] : k;
            int const slot = old_step_even ? opposite[q] : q;
            state(si, sj, sk, slot) = EncodePopulation(population, weights[q]);
          }
          return;
        }
        Real values[d3q19::ndir];
        Real known_mass = 0.0;
        Real opposite_mass = 0.0;
        for (int q = 0; q < d3q19::ndir; ++q) {
          int const normal_direction =
              axis == 0 ? cx[q] : (axis == 1 ? cy[q] : cz[q]);
          if (normal_direction * inward <= 0) {
            values[q] = new_physical.Read(stored, i, j, k, q);
            known_mass += values[q];
          }
        }
        for (int q = 0; q < d3q19::ndir; ++q) {
          int const normal_direction =
              axis == 0 ? cx[q] : (axis == 1 ? cy[q] : cz[q]);
          if (normal_direction * inward > 0) {
            opposite_mass += values[opposite[q]];
          }
        }
        Real const sum = known_mass + opposite_mass;
        // The outlet returned above; only the characteristic inlet remains.
        constexpr Real sound_speed = Real(0.5773502691896257645);
        Real const reference_normal = inward * far_velocity[axis];
        Real const linear = Real(1.0) - reference_normal - sound_speed;
        Real const quadratic = sound_speed / far_density;
        Real const rho =
            Real(2.0) * sum /
            (linear + std::sqrt(linear * linear + Real(4.0) * quadratic * sum));
        Real const inward_velocity =
            reference_normal - sound_speed * (rho / far_density - Real(1.0));
        Real velocity[3] = {far_velocity[0], far_velocity[1], far_velocity[2]};
        velocity[axis] = inward * inward_velocity;
        Real tangential_momentum[3] = {0.0, 0.0, 0.0};
        for (int q = 0; q < d3q19::ndir; ++q) {
          int const direction[3] = {cx[q], cy[q], cz[q]};
          if (direction[axis] * inward > 0) {
            values[q] = values[opposite[q]] +
                        Equilibrium(weights[q], cx[q], cy[q], cz[q], rho,
                                    velocity[0], velocity[1], velocity[2]) -
                        Equilibrium(weights[q], -cx[q], -cy[q], -cz[q], rho,
                                    velocity[0], velocity[1], velocity[2]);
          }
          for (int tangent = 0; tangent < 3; ++tangent) {
            if (tangent != axis) {
              tangential_momentum[tangent] += direction[tangent] * values[q];
            }
          }
        }
        Real correction[3] = {0.0, 0.0, 0.0};
        for (int tangent = 0; tangent < 3; ++tangent) {
          if (tangent != axis) {
            correction[tangent] = Real(0.5) * (rho * velocity[tangent] -
                                               tangential_momentum[tangent]);
          }
        }
        for (int q = 0; q < d3q19::ndir; ++q) {
          int const direction[3] = {cx[q], cy[q], cz[q]};
          if (direction[axis] * inward > 0) {
            for (int tangent = 0; tangent < 3; ++tangent) {
              if (tangent != axis) {
                values[q] += direction[tangent] * correction[tangent];
              }
            }
            int const si = old_step_even ? i - cx[q] : i;
            int const sj = old_step_even ? j - cy[q] : j;
            int const sk = old_step_even ? k - cz[q] : k;
            int const slot = old_step_even ? opposite[q] : q;
            state(si, sj, sk, slot) = EncodePopulation(values[q], weights[q]);
          }
        }
      });
    }
    for (Box const& edge : m_intersections[local_box]) {
      ParallelFor(edge, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        for (int q = 0; q < d3q19::ndir; ++q) {
          bool const missing =
              (open_faces[0] && i == domain_lo[0] && cx[q] > 0) ||
              (open_faces[1] && i == domain_hi[0] && cx[q] < 0) ||
              (open_faces[2] && j == domain_lo[1] && cy[q] > 0) ||
              (open_faces[3] && j == domain_hi[1] && cy[q] < 0) ||
              (open_faces[4] && k == domain_lo[2] && cz[q] > 0) ||
              (open_faces[5] && k == domain_hi[2] && cz[q] < 0);
          if (!missing) {
            continue;
          }
          Real const population =
              Equilibrium(weights[q], cx[q], cy[q], cz[q], far_density,
                          far_velocity[0], far_velocity[1], far_velocity[2]);
          int const si = old_step_even ? i - cx[q] : i;
          int const sj = old_step_even ? j - cy[q] : j;
          int const sk = old_step_even ? k - cz[q] : k;
          int const slot = old_step_even ? opposite[q] : q;
          state(si, sj, sk, slot) = EncodePopulation(population, weights[q]);
        }
      });
    }
  }
  Gpu::streamSynchronize();
}

} // namespace lbm3d
