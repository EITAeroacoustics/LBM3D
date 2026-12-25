#include "ReflectingBoundary.H"
#include "MpiProfile.H"
#include "SpecularSource.H"

#include <AMReX_BoxList.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>

#include <utility>

using namespace amrex;

namespace lbm3d {
namespace {
// For each tangent axis put the outward link in the first pair of slots.
// Both can be needed at a patch corner. At the low edge it is the minus
// link, at the high edge the plus link. The high ghost reads the next
// patch's low edge, including across a periodic wrap. Interior slots need
// only agree between the local pack and read.
template <class Array>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE int
TangentSlot(Array const& surface, int normal, GpuArray<int, 3> const& x,
            GpuArray<int, 3> const& velocity) noexcept {
  int const first = normal == 0 ? 1 : 0;
  int const second = normal == 2 ? 1 : 2;
  int const axis = velocity[first] ? first : second;
  int const begin = surface.begin[axis], end = surface.end[axis];
  bool const minus = x[axis] == begin + 1 || x[axis] == end - 1;
  return (axis == second) + ((velocity[axis] < 0) == minus ? 0 : 2);
}
} // namespace

ReflectingBoundary::ReflectingBoundary(DistributionFab& distribution,
                                       Geometry const& geometry,
                                       BoundaryConditions const& boundary)
    : m_distribution(distribution), m_periodicity(geometry.periodicity()) {
  auto const& domain = geometry.Domain();
  for (int axis = 0; axis < 3; ++axis) {
    m_domain_lo[axis] = domain.smallEnd(axis);
    m_domain_hi[axis] = domain.bigEnd(axis);
    m_face_conditions[2 * axis] = boundary.lo[axis];
    m_face_conditions[2 * axis + 1] = boundary.hi[axis];
  }

  auto const& boxes = distribution.boxArray();
  auto const planes = detail::BoundaryFaces(domain);
  GpuArray<int, 6> no_surface{};
  no_surface.fill(-1);
  std::vector<GpuArray<int, 6>> local_specular_boxes;
  std::vector<detail::SurfaceGroup> pack;
  // Only the four diagonals pointing out of each symmetry face need
  // tangential transport. Their surface values are exchanged independently
  // of the distribution halo and occupy area, rather than volume, storage.
  for (int face_id = 0; face_id < 6; ++face_id) {
    int const axis = face_id / 2;
    if (!IsSpecular(m_face_conditions[face_id])) {
      continue;
    }
    BoxList face_boxes;
    std::vector<int> parent_boxes;
    Vector<int> owners;
    auto plan = std::make_unique<SpecularFace>();
    for (auto const& [parent, cells] : boxes.intersections(planes[face_id])) {
      // A one-cell tangent has both outward signs at the same location.
      // Decide from the replicated layout so all ranks use the same width.
      for (int d = 0; d < 3; ++d)
        if (d != axis && cells.length(d) == 1)
          plan->exchange_components = tangential_directions_per_face;
      face_boxes.push_back(cells);
      parent_boxes.push_back(parent);
      owners.push_back(distribution.DistributionMap()[parent]);
    }
    if (parent_boxes.empty()) {
      continue;
    }
    // D3Q19 has one tangential component per outgoing diagonal, so face
    // edges and normal ghosts are unnecessary.
    IntVect surface_ghost(1);
    surface_ghost[axis] = 0;
    // Each face patch lies in exactly one valid box. Exclude ghosts.
    BoxArray const patches(std::move(face_boxes));
    DistributionMapping const mapping(std::move(owners));
    plan->outgoing.define(patches, mapping, tangential_directions_per_face,
                          surface_ghost);
    for (int surface_box = 0; surface_box < parent_boxes.size();
         ++surface_box) {
      int const parent_box = parent_boxes[surface_box];
      AMREX_ALWAYS_ASSERT(boxes[parent_box].contains(patches[surface_box]) &&
                          mapping[surface_box] ==
                              distribution.DistributionMap()[parent_box]);
    }
    auto const& local_patches = plan->outgoing.IndexArray();
    if (!local_patches.empty() && local_specular_boxes.empty())
      local_specular_boxes.resize(distribution.local_size(), no_surface);
    for (int surface = 0; surface < local_patches.size(); ++surface) {
      int const patch = local_patches[surface];
      int const local = distribution.localindex(parent_boxes[patch]);
      AMREX_ALWAYS_ASSERT(local >= 0);
      local_specular_boxes[local][face_id] = surface;
      detail::SurfaceGroup::Append(pack, patches[patch], local,
                                   {face_id, surface});
    }
    m_specular_faces[face_id] = std::move(plan);
  }
  m_pack.Upload(pack);
  std::vector<detail::ReflectingGroup> groups;
  for (MFIter mfi(distribution, false); mfi.isValid(); ++mfi) {
    int const local_box = mfi.LocalIndex();
    auto const& surfaces = local_specular_boxes.empty()
                               ? no_surface
                               : local_specular_boxes[local_box];
    BoxList faces;
    for (int face = 0; face < 6; ++face) {
      if (!IsReflectingBoundary(m_face_conditions[face]))
        continue;
      auto const cells = mfi.validbox() & planes[face];
      if (cells.ok())
        faces.push_back(cells);
    }
    // Corner cells may belong to several faces. Visit each cell once so a
    // diagonal population crossing two reflecting faces is reflected once.
    for (Box const& cells : removeOverlap(faces)) {
      detail::ReflectingGroup::Append(groups, cells, local_box, surfaces);
    }
  }
  m_groups.Upload(groups);
#if LBM_ENABLE_TEST_HOOKS
  // Each disjoint patch contributes its full size once, including its tail.
  Long boundary_cells = 0;
  for (auto const& group : groups)
    boundary_cells += group.cells.numPts();
  profile::ReportReflectingWork(boundary_cells, m_groups.size(),
                                detail::ReflectingGroup::width);
#endif
}

void ReflectingBoundary::Apply(bool old_step_even) {
  auto const storage = m_distribution.const_arrays();
  auto const opposite = d3q19::opposite;
  auto const cx = d3q19::cx;
  auto const cy = d3q19::cy;
  auto const cz = d3q19::cz;
  GpuArray<MultiArray4<Population>, 6> outputs{};
  GpuArray<bool, 6> compact{};
  bool has_specular_face = false;
  for (int face = 0; face < 6; ++face) {
    if (m_specular_faces[face]) {
      compact[face] = m_specular_faces[face]->exchange_components == 2;
      outputs[face] = m_specular_faces[face]->outgoing.arrays();
      has_specular_face = true;
    }
  }
  detail::SubmitCells(
      m_pack, [=] AMREX_GPU_DEVICE(int local, detail::SurfacePatch patch, int i,
                                   int j, int k) noexcept {
        constexpr auto directions = d3q19::outgoing_face_directions;
        auto const state = storage[local];
        auto const outgoing = outputs[patch.face][patch.local];
        for (int c = 0; c < tangential_directions_per_face; ++c) {
          int const q = directions[patch.face][1 + c];
          int const slot = compact[patch.face]
                               ? TangentSlot(outgoing, patch.face / 2,
                                             {i, j, k}, {cx[q], cy[q], cz[q]})
                               : c;
          outgoing(i, j, k, slot) =
              old_step_even ? state(i, j, k, opposite[q])
                            : state(i + cx[q], j + cy[q], k + cz[q], q);
        }
      });
  if (has_specular_face) {
    Gpu::streamSynchronize();
    for (auto& face : m_specular_faces) {
      if (face) {
        face->outgoing.FillBoundary(0, face->exchange_components, m_periodicity,
                                    true);
      }
    }
  }

  auto const domain_lo = m_domain_lo;
  auto const domain_hi = m_domain_hi;
  auto const face_conditions = m_face_conditions;
  auto const specular_directions = d3q19::specular_directions;
  GpuArray<int, 3> periodic_axes{};
  for (int axis = 0; axis < 3; ++axis) {
    periodic_axes[axis] = m_periodicity.isPeriodic(axis);
  }

  // Ranks with no local reflecting cells still participate in the
  // specular exchange above. The local write plan may be empty.
  if (m_groups.empty())
    return;
  auto const states = m_distribution.arrays();
  GpuArray<MultiArray4<Population const>, 6> surfaces{};
  for (int face = 0; face < 6; ++face) {
    if (m_specular_faces[face])
      surfaces[face] = m_specular_faces[face]->outgoing.const_arrays();
  }
  auto const masks = detail::face_masks;
  detail::SubmitCells(m_groups, [=] AMREX_GPU_DEVICE(
                                    int local, GpuArray<int, 6> const& boxes,
                                    int i, int j, int k) noexcept {
    constexpr auto directions = d3q19::outgoing_face_directions;
    auto const& state = states[local];
    // Bounce-back belongs to its source cell. This includes links that
    // cross two symmetry planes, for which both normal components reverse.
    unsigned seen = 0, bounce = 0;
    for (int face = 0; face < 6; ++face) {
      int const axis = face / 2;
      int const x = axis == 0 ? i : axis == 1 ? j : k;
      if (x != (face % 2 ? domain_hi[axis] : domain_lo[axis]) ||
          !IsReflectingBoundary(face_conditions[face]))
        continue;
      unsigned const mask = masks[face];
      bounce |= face_conditions[face] == BoundaryCondition::NoSlipWall
                    ? mask
                    : (seen & mask);
      seen |= mask;
    }
    for (int q = 1; q < d3q19::ndir; ++q) {
      if (bounce & (1u << q)) {
        int const neighbor_i = i + cx[q], neighbor_j = j + cy[q],
                  neighbor_k = k + cz[q];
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
        int const q = directions[face_id][1 + component];
        auto const source =
            detail::FindSpecularSource({i, j, k}, {cx[q], cy[q], cz[q]}, axis,
                                       domain_lo, domain_hi, periodic_axes);
        if (!source.exists) {
          continue;
        }
        int const reflected = specular_directions[axis][q];
        auto const& surface = surfaces[face_id][boxes[face_id]];
        int const slot = compact[face_id]
                             ? TangentSlot(surface, axis, source.index,
                                           {cx[q], cy[q], cz[q]})
                             : component;
        Population const outgoing =
            surface(source.index[0], source.index[1], source.index[2], slot);
        if (old_step_even) {
          state(i - cx[reflected], j - cy[reflected], k - cz[reflected],
                opposite[reflected]) = outgoing;
        } else {
          state(i, j, k, reflected) = outgoing;
        }
      }
      int const q = directions[face_id][0];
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
