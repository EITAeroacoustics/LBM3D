#include <AMReX_BLProfiler.H>
#include "OpenBoundary.H"
#include "Equilibrium.H"
#include "PhysicalPopulations.H"
#include "SpecularSource.H"

#include <AMReX_Array4.H>
#include <AMReX_BoxList.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>

#include <array>
#include <utility>

using namespace amrex;

namespace lbm3d {

OpenBoundary::OpenBoundary(DistributionFab& distribution, Box const& domain,
                           BoundaryConditions const& boundary)
    : m_distribution(distribution),
      m_reference_density(boundary.reference_density) {
  for (int axis = 0; axis < 3; ++axis) {
    m_domain_lo[axis] = domain.smallEnd(axis);
    m_domain_hi[axis] = domain.bigEnd(axis);
    m_reference_velocity[axis] = boundary.reference_velocity[axis];
    m_face_conditions[2 * axis] = boundary.lo[axis];
    m_face_conditions[2 * axis + 1] = boundary.hi[axis];
  }
  for (MFIter mfi(distribution, false); mfi.isValid(); ++mfi) {
    LocalPlan plan{};
    plan.local_box = distribution.localindex(mfi.index());
    Box const& fab_box = distribution.boxArray()[mfi.index()];
    std::array<Box, 6> faces;
    bool has_open_face = false;
    for (int face_id = 0; face_id < 6; ++face_id) {
      BoundaryCondition const condition = m_face_conditions[face_id];
      if (!IsOpenBoundary(condition) && !IsReflectingBoundary(condition)) {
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
      if (faces[face_id].ok() && IsOpenBoundary(condition)) {
        has_open_face = true;
      }
    }
    if (!has_open_face) {
      continue;
    }
    BoxList intersections;
    for (int first = 0; first < 6; ++first) {
      if (!faces[first].ok() || !IsOpenBoundary(m_face_conditions[first])) {
        continue;
      }
      Box interior = faces[first];
      for (int other = 0; other < 6; ++other) {
        if (other == first ||
            (!IsOpenBoundary(m_face_conditions[other]) &&
             !IsReflectingBoundary(m_face_conditions[other])) ||
            other / 2 == first / 2) {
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
        if ((IsReflectingBoundary(m_face_conditions[other]) || other > first) &&
            faces[other].ok()) {
          Box const edge = faces[first] & faces[other];
          if (edge.ok()) {
            intersections.push_back(edge);
          }
        }
      }
      plan.face_interiors[first] = interior;
    }
    for (Box const& edge : removeOverlap(intersections)) {
      plan.intersections.push_back(edge);
    }
    m_local_plans.push_back(std::move(plan));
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
                         PhysicalPopulationReader post_step_reader) {
  BL_PROFILE("LBM.OpenBoundary::Apply");
  if (m_local_plans.empty()) {
    return;
  }
  auto const reference_velocity = m_reference_velocity;
  Real const reference_density = m_reference_density;
  auto const weights = m_weights;
  auto const cx = m_cx;
  auto const cy = m_cy;
  auto const cz = m_cz;
  auto const opposite = m_opposite;
  auto const domain_lo = m_domain_lo;
  auto const domain_hi = m_domain_hi;
  auto const face_conditions = m_face_conditions;
  GpuArray<int, 3> periodic_axes{};
  for (int axis = 0; axis < 3; ++axis) {
    periodic_axes[axis] =
        face_conditions[2 * axis] == BoundaryCondition::Periodic;
  }
  auto const store_population =
      [=] AMREX_GPU_DEVICE(Array4<Population> const& state, int i, int j, int k,
                           int q, Real population) noexcept {
        int const storage_i = old_step_even ? i - cx[q] : i;
        int const storage_j = old_step_even ? j - cy[q] : j;
        int const storage_k = old_step_even ? k - cz[q] : k;
        int const storage_direction = old_step_even ? opposite[q] : q;
        state(storage_i, storage_j, storage_k, storage_direction) =
            EncodePopulation(population, weights[q]);
      };
  // Both a regular x face cell and its intersection with a symmetry face
  // obey the same velocity/density non-equilibrium extrapolation.
  auto const reconstruct_x_boundary_cell =
      [=] AMREX_GPU_DEVICE(Array4<Population> const& state,
                           Array4<Population const> const& stored,
                           int local_box, int i, int j, int k,
                           bool inlet) noexcept {
        int const inner_i = i + (inlet ? 1 : -1);
        Real inner_populations[d3q19::ndir];
        post_step_reader.ReadCell(stored, inner_i, j, k, inner_populations);
        Moments const inner = post_step_reader.MomentsFrom(
            inner_populations, local_box, inner_i, j, k);
        Real const rho = inlet ? inner.rho : reference_density;
        Real const ux = inlet ? reference_velocity[0] : inner.ux;
        Real const uy = inlet ? reference_velocity[1] : inner.uy;
        Real const uz = inlet ? reference_velocity[2] : inner.uz;
        for (int q = 0; q < d3q19::ndir; ++q) {
          Real const population =
              Equilibrium(weights[q], cx[q], cy[q], cz[q], rho, ux, uy, uz) +
              inner_populations[q] -
              Equilibrium(weights[q], cx[q], cy[q], cz[q], inner.rho, inner.ux,
                          inner.uy, inner.uz);
          store_population(state, i, j, k, q, population);
        }
      };

  auto const states = m_distribution.arrays();
  auto const stored_states = m_distribution.const_arrays();
  for (LocalPlan const& plan : m_local_plans) {
    int const local_box = plan.local_box;
    auto const state = states[local_box];
    auto const stored = stored_states[local_box];
    for (int face_id = 0; face_id < 6; ++face_id) {
      Box const& face = plan.face_interiors[face_id];
      if (!face.ok()) {
        continue;
      }
      int const axis = face_id / 2;
      int const inward_offset = face_id % 2 == 0 ? 1 : -1;
      if (axis == 0) {
        // Guo-Zheng-Shi non-equilibrium extrapolation: prescribe velocity at
        // x-min or density at x-max, and carry the other moments and kinetic
        // departure from the adjacent fluid cell.
        // The post-step AA mapping assigns one slot to each (cell, direction).
        // Writes for this face cannot overwrite reads of the inner cell.
        ParallelFor(face, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
          reconstruct_x_boundary_cell(state, stored, local_box, i, j, k,
                                      face_id == 0);
        });
      } else {
        ParallelFor(face, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
          for (int q = 0; q < d3q19::ndir; ++q) {
            int const normal_direction = axis == 1 ? cy[q] : cz[q];
            if (normal_direction * inward_offset <= 0) {
              continue;
            }
            Real const population =
                Equilibrium(weights[q], cx[q], cy[q], cz[q], reference_density,
                            reference_velocity[0], reference_velocity[1],
                            reference_velocity[2]);
            store_population(state, i, j, k, q, population);
          }
        });
      }
    }
    for (Box const& edge : plan.intersections) {
      ParallelFor(edge, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        bool const open_x_min =
            IsOpenBoundary(face_conditions[0]) && i == domain_lo[0];
        bool const open_x_max =
            IsOpenBoundary(face_conditions[1]) && i == domain_hi[0];
        bool const open_y_min =
            IsOpenBoundary(face_conditions[2]) && j == domain_lo[1];
        bool const open_y_max =
            IsOpenBoundary(face_conditions[3]) && j == domain_hi[1];
        bool const open_z_min =
            IsOpenBoundary(face_conditions[4]) && k == domain_lo[2];
        bool const open_z_max =
            IsOpenBoundary(face_conditions[5]) && k == domain_hi[2];
        bool const on_symmetry_face =
            (face_conditions[2] == BoundaryCondition::Symmetry &&
             j == domain_lo[1]) ||
            (face_conditions[3] == BoundaryCondition::Symmetry &&
             j == domain_hi[1]) ||
            (face_conditions[4] == BoundaryCondition::Symmetry &&
             k == domain_lo[2]) ||
            (face_conditions[5] == BoundaryCondition::Symmetry &&
             k == domain_hi[2]);
        // A second open face keeps its incoming-link rule at triple corners.
        if ((open_x_min || open_x_max) && on_symmetry_face &&
            !(open_y_min || open_y_max || open_z_min || open_z_max)) {
          reconstruct_x_boundary_cell(state, stored, local_box, i, j, k,
                                      i == domain_lo[0]);
          return;
        }
        for (int q = 0; q < d3q19::ndir; ++q) {
          bool const missing =
              (open_x_min && cx[q] > 0) || (open_x_max && cx[q] < 0) ||
              (open_y_min && cy[q] > 0) || (open_y_max && cy[q] < 0) ||
              (open_z_min && cz[q] > 0) || (open_z_max && cz[q] < 0);
          if (!missing) {
            continue;
          }
          bool reflection_owned = false;
          GpuArray<int, 3> const cell{i, j, k};
          GpuArray<int, 3> const velocity{cx[q], cy[q], cz[q]};
          for (int face_id = 0; face_id < 6; ++face_id) {
            if (!IsReflectingBoundary(face_conditions[face_id])) {
              continue;
            }
            int const axis = face_id / 2;
            bool const low = face_id % 2 == 0;
            if (cell[axis] != (low ? domain_lo[axis] : domain_hi[axis]) ||
                velocity[axis] * (low ? 1 : -1) <= 0) {
              continue;
            }
            reflection_owned |=
                face_conditions[face_id] != BoundaryCondition::Symmetry ||
                detail::FindSpecularSource(cell, velocity, axis, domain_lo,
                                           domain_hi, periodic_axes)
                    .exists;
          }
          // At an open/symmetry edge the reflected diagonal has a tangential
          // source. If that source lies outside an open face, the open module
          // owns this population instead.
          if (reflection_owned) {
            continue;
          }
          Real const population =
              Equilibrium(weights[q], cx[q], cy[q], cz[q], reference_density,
                          reference_velocity[0], reference_velocity[1],
                          reference_velocity[2]);
          store_population(state, i, j, k, q, population);
        }
      });
    }
  }
}

} // namespace lbm3d
