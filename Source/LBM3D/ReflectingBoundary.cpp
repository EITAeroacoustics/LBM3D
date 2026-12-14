#include "ReflectingBoundary.H"
#include "MpiProfile.H"
#include "SpecularSource.H"

#include <AMReX_BoxList.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>

#include <utility>

using namespace amrex;

namespace lbm3d {

ReflectingBoundary::ReflectingBoundary(DistributionFab& distribution,
                                       Box const& domain,
                                       BoundaryConditions const& boundary)
    : m_distribution(distribution) {
  for (int axis = 0; axis < 3; ++axis) {
    m_domain_lo[axis] = domain.smallEnd(axis);
    m_domain_hi[axis] = domain.bigEnd(axis);
    m_face_conditions[2 * axis] = boundary.lo[axis];
    m_face_conditions[2 * axis + 1] = boundary.hi[axis];
  }
  IntVect periodic_length(0);
  for (int axis = 0; axis < 3; ++axis) {
    if (boundary.lo[axis] == BoundaryCondition::Periodic) {
      periodic_length[axis] = domain.length(axis);
    }
  }
  m_periodicity = Periodicity(periodic_length);
  for (int q = 0; q < d3q19::ndir; ++q) {
    m_cx[q] = d3q19::cx[q];
    m_cy[q] = d3q19::cy[q];
    m_cz[q] = d3q19::cz[q];
    m_opposite[q] = d3q19::opposite[q];
  }
  for (int axis = 0; axis < 3; ++axis) {
    for (int q = 0; q < d3q19::ndir; ++q) {
      m_specular_directions[axis * d3q19::ndir + q] =
          d3q19::specular_directions[axis][q];
    }
  }

  auto const& boxes = distribution.boxArray();
  std::vector<GpuArray<int, 6>> local_specular_boxes(distribution.local_size());
  for (auto& local_faces : local_specular_boxes) {
    local_faces.fill(-1);
  }
  // Only the four diagonals pointing out of each symmetry face need
  // tangential transport. Their surface values are exchanged independently
  // of the distribution halo and occupy area, rather than volume, storage.
  for (int face_id = 0; face_id < 6; ++face_id) {
    int const axis = face_id / 2;
    bool const high = face_id % 2 != 0;
    if (!IsSpecular(m_face_conditions[face_id])) {
      continue;
    }
    auto const& outgoing_directions = d3q19::outgoing_face_directions[face_id];
    m_face_normal_direction[face_id] = outgoing_directions[0];
    for (int component = 0; component < tangential_directions_per_face;
         ++component) {
      m_face_tangential_directions[face_id * tangential_directions_per_face +
                                   component] =
          outgoing_directions[1 + component];
    }
    Box face = domain;
    if (high) {
      face.setSmall(axis, domain.bigEnd(axis));
    } else {
      face.setBig(axis, domain.smallEnd(axis));
    }
    BoxList face_boxes;
    auto plan = std::make_unique<SpecularFace>();
    for (auto const& [parent, cells] : boxes.intersections(face)) {
      face_boxes.push_back(cells);
      plan->parent_boxes.push_back(parent);
    }
    if (plan->parent_boxes.empty()) {
      continue;
    }
    // D3Q19 has one tangential component per outgoing diagonal, so face
    // edges and normal ghosts are unnecessary.
    IntVect surface_ghost(1);
    surface_ghost[axis] = 0;
    // Each face patch lies in exactly one valid box. Exclude ghosts.
    BoxArray const patches(std::move(face_boxes));
    auto const mapping = amrex::MakeSimilarDM(
        patches, boxes, distribution.DistributionMap(), IntVect(0));
    plan->outgoing.define(patches, mapping, tangential_directions_per_face,
                          surface_ghost);
    for (int surface_box = 0; surface_box < plan->parent_boxes.size();
         ++surface_box) {
      int const parent_box = plan->parent_boxes[surface_box];
      AMREX_ALWAYS_ASSERT(mapping[surface_box] ==
                          distribution.DistributionMap()[parent_box]);
      if (mapping[surface_box] == ParallelDescriptor::MyProc()) {
        local_specular_boxes[distribution.localindex(parent_box)][face_id] =
            plan->outgoing.localindex(surface_box);
      }
    }
    m_specular_faces[face_id] = std::move(plan);
  }
  std::vector<detail::ReflectingGroup> groups;
  for (MFIter mfi(distribution, false); mfi.isValid(); ++mfi) {
    int const local_box = mfi.LocalIndex();
    BoxList faces;
    for (int axis = 0; axis < 3; ++axis) {
      if (IsReflectingBoundary(m_face_conditions[2 * axis])) {
        Box face = domain;
        face.setBig(axis, domain.smallEnd(axis));
        Box const cells = boxes[mfi.index()] & face;
        if (cells.ok()) {
          faces.push_back(cells);
        }
      }
      if (IsReflectingBoundary(m_face_conditions[2 * axis + 1])) {
        Box face = domain;
        face.setSmall(axis, domain.bigEnd(axis));
        Box const cells = boxes[mfi.index()] & face;
        if (cells.ok()) {
          faces.push_back(cells);
        }
      }
    }
    // Corner cells may belong to several faces. Visit each cell once so a
    // diagonal population crossing two reflecting faces is reflected once.
    for (Box const& cells : removeOverlap(faces)) {
      for (Long first = 0; first < cells.numPts(); first += group_size) {
        groups.push_back({BoxIndexer(cells), first, local_box,
                          local_specular_boxes[local_box]});
      }
    }
  }
  m_groups.resize(groups.size());
  Gpu::copy(Gpu::hostToDevice, groups.begin(), groups.end(), m_groups.begin());
#if LBM_ENABLE_TEST_HOOKS
  // Each disjoint patch contributes its full size once, including its tail.
  Long boundary_cells = 0;
  for (auto const& group : groups)
    if (group.first == 0)
      boundary_cells += group.cells.numPts();
  profile::ReportReflectingWork(boundary_cells, groups.size(), group_size);
#endif
}

void ReflectingBoundary::Apply(bool old_step_even) {
  auto const storage = m_distribution.const_arrays();
  auto const face_tangential_directions = m_face_tangential_directions;
  auto const opposite_directions = m_opposite;
  auto const cx = m_cx;
  auto const cy = m_cy;
  auto const cz = m_cz;
  bool has_specular_face = false;
  for (int face_id = 0; face_id < 6; ++face_id) {
    auto* face = m_specular_faces[face_id].get();
    if (!face) {
      continue;
    }
    has_specular_face = true;
    for (MFIter mfi(face->outgoing, false); mfi.isValid(); ++mfi) {
      int const parent_box = face->parent_boxes[mfi.index()];
      auto const state = storage[m_distribution.localindex(parent_box)];
      auto const outgoing = face->outgoing[mfi].array();
      ParallelFor(
          mfi.validbox(), tangential_directions_per_face,
          [=] AMREX_GPU_DEVICE(int i, int j, int k, int component) noexcept {
            int const q =
                face_tangential_directions[face_id *
                                               tangential_directions_per_face +
                                           component];
            outgoing(i, j, k, component) =
                old_step_even ? state(i, j, k, opposite_directions[q])
                              : state(i + cx[q], j + cy[q], k + cz[q], q);
          });
    }
  }
  if (has_specular_face) {
    Gpu::streamSynchronize();
    for (auto& face : m_specular_faces) {
      if (face) {
        face->outgoing.FillBoundary(m_periodicity, true);
      }
    }
  }

  auto const domain_lo = m_domain_lo;
  auto const domain_hi = m_domain_hi;
  auto const face_conditions = m_face_conditions;
  auto const opposite = m_opposite;
  auto const specular_directions = m_specular_directions;
  auto const face_normal_direction = m_face_normal_direction;
  GpuArray<int, 3> periodic_axes{};
  for (int axis = 0; axis < 3; ++axis) {
    periodic_axes[axis] = m_periodicity.isPeriodic(axis);
  }

  // Ranks with no local reflecting cells still participate in the
  // specular exchange above. Only the final, independent writes are batched.
  if (m_groups.empty())
    return;
  auto const states = m_distribution.arrays();
  GpuArray<MultiArray4<Population const>, 6> surfaces{};
  for (int face = 0; face < 6; ++face) {
    if (m_specular_faces[face])
      surfaces[face] = m_specular_faces[face]->outgoing.const_arrays();
  }
  auto const* groups = m_groups.data();
  ParallelFor<group_size>(
      Long(m_groups.size()) * group_size,
      [=] AMREX_GPU_DEVICE(Long index) noexcept {
        auto const& group = groups[index / group_size];
        Long const cell = group.first + index % group_size;
        if (cell >= Long(group.cells.numPts()))
          return;
        auto const [i, j, k] = group.cells(cell);
        auto const& state = states[group.local_box];
        // Bounce-back belongs to its source cell. This includes links that
        // cross two symmetry planes, for which both normal components reverse.
        for (int q = 1; q < d3q19::ndir; ++q) {
          int const neighbor_i = i + cx[q];
          int const neighbor_j = j + cy[q];
          int const neighbor_k = k + cz[q];
          int const neighbor_cell[3] = {neighbor_i, neighbor_j, neighbor_k};
          int crossed_reflecting_count = 0;
          bool use_bounce_back = false;
          for (int axis = 0; axis < 3; ++axis) {
            if (neighbor_cell[axis] < domain_lo[axis] ||
                neighbor_cell[axis] > domain_hi[axis]) {
              int const face_id =
                  2 * axis + (neighbor_cell[axis] > domain_hi[axis]);
              BoundaryCondition const condition = face_conditions[face_id];
              if (!IsReflectingBoundary(condition)) {
                continue;
              }
              ++crossed_reflecting_count;
              use_bounce_back |= condition == BoundaryCondition::NoSlipWall;
            }
          }
          if (crossed_reflecting_count != 0 &&
              (use_bounce_back || crossed_reflecting_count == 2)) {
            Population const outgoing =
                old_step_even ? state(i, j, k, opposite[q])
                              : state(neighbor_i, neighbor_j, neighbor_k, q);
            if (old_step_even) {
              state(neighbor_i, neighbor_j, neighbor_k, q) = outgoing;
            } else {
              state(i, j, k, opposite[q]) = outgoing;
            }
          }
        }

        // For a symmetry face, destination minus tangential velocity gives
        // the source cell. It can lie on a different FAB or MPI rank, so the
        // four diagonal values come from the compact face buffer.
        for (int face_id = 0; face_id < 6; ++face_id) {
          int const axis = face_id / 2;
          bool const high = face_id % 2 != 0;
          BoundaryCondition const condition = face_conditions[face_id];
          int const coordinate = axis == 0 ? i : axis == 1 ? j : k;
          if (!IsSpecular(condition) ||
              coordinate != (high ? domain_hi[axis] : domain_lo[axis])) {
            continue;
          }
          for (int component = 0; component < tangential_directions_per_face;
               ++component) {
            int const q =
                face_tangential_directions[face_id *
                                               tangential_directions_per_face +
                                           component];
            auto const source = detail::FindSpecularSource(
                {i, j, k}, {cx[q], cy[q], cz[q]}, axis, domain_lo, domain_hi,
                periodic_axes);
            if (!source.exists) {
              continue;
            }
            int const reflected = specular_directions[axis * d3q19::ndir + q];
            auto const& surface =
                surfaces[face_id][group.specular_boxes[face_id]];
            Population const outgoing = surface(
                source.index[0], source.index[1], source.index[2], component);
            if (old_step_even) {
              state(i - cx[reflected], j - cy[reflected], k - cz[reflected],
                    opposite[reflected]) = outgoing;
            } else {
              state(i, j, k, reflected) = outgoing;
            }
          }
          int const q = face_normal_direction[face_id];
          int const reflected = opposite[q];
          Population const outgoing =
              old_step_even ? state(i, j, k, opposite[q])
                            : state(i + cx[q], j + cy[q], k + cz[q], q);
          if (old_step_even) {
            state(i - cx[reflected], j - cy[reflected], k - cz[reflected],
                  opposite[reflected]) = outgoing;
          } else {
            state(i, j, k, reflected) = outgoing;
          }
        }
      });
}

} // namespace lbm3d
