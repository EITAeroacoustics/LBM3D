#include <AMReX_BLProfiler.H>
#include "OpenBoundary.H"
#include "LBM3D.H"
#include "AAWorkPlan.H"
#include <AMReX_Reduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <optional>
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

// Reuse the closure's disjoint patches, not a volume mask. Each group
// contributes up to 128 consecutive cells. Allocate only on explicit request.
struct OpenBoundary::MassWindow {
  static constexpr int width = 128;
  struct Group {
    Box cells;
    Long first;
    int local, strength;
  };
  struct Totals {
    ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum> boundary;
    ReduceData<double, double, double> links{boundary};
    ReduceOps<ReduceOpSum> source;
    ReduceData<double> absorption{source};
  };
  Gpu::DeviceVector<Group> faces, patches;
  std::optional<Totals> sums;
};

OpenBoundary::~OpenBoundary() = default;

void OpenBoundary::BeginMass(detail::AAWorkPlan const& plan) {
  AMREX_ALWAYS_ASSERT(!m_mass);
  m_mass = std::make_unique<MassWindow>();
  std::vector<MassWindow::Group> groups;
  auto append = [&](Box const& cells, int local, int strength) {
    if (!cells.ok())
      return;
    for (Long first = 0; first < cells.numPts(); first += MassWindow::width)
      groups.push_back({cells, first, local, strength});
  };
  auto upload = [&](auto& destination) {
    destination.resize(groups.size());
    if (!groups.empty())
      Gpu::copy(Gpu::hostToDevice, groups.begin(), groups.end(),
                destination.begin());
    groups.clear();
  };
  for (auto const& local : m_local_plans) {
    for (auto const& face : local.face_interiors)
      append(face, local.local_box, -1);
    for (auto const& edge : local.intersections)
      append(edge, local.local_box, -1);
  }
  upload(m_mass->faces);
  for (int local = 0; local < plan.sponge_patches.size(); ++local)
    for (auto const& patch : plan.sponge_patches[local])
      append(patch.cells, local, patch.strength_box);
  upload(m_mass->patches);
}

void OpenBoundary::SampleMass(PhysicalPopulationReader reader, bool before) {
  if (m_mass->faces.empty())
    return;
  if (!m_mass->sums)
    m_mass->sums.emplace();
  auto& sums = *m_mass->sums;
  auto const groups = m_mass->faces.data();
  auto const states = m_distribution.const_arrays();
  auto const lo = m_domain_lo, hi = m_domain_hi;
  auto const conditions = m_face_conditions;
  constexpr int width = MassWindow::width;
  sums.boundary.eval(
      Long(m_mass->faces.size()) * width, sums.links,
      [=] AMREX_GPU_DEVICE(
          Long index) noexcept -> GpuTuple<double, double, double> {
        auto const& group = groups[index / width];
        Long const cell = group.first + index % width;
        if (cell >= group.cells.numPts())
          return {0., 0., 0.};
        auto const iv = group.cells.atOffset(cell);
        int const i = iv[0], j = iv[1], k = iv[2];
        auto const state = states[group.local];
        constexpr auto cx = d3q19::cx;
        constexpr auto cy = d3q19::cy;
        constexpr auto cz = d3q19::cz;
        double incoming = 0., outgoing = 0., known = 0.;
        for (int q = 0; q < d3q19::ndir; ++q) {
          int const source[3] = {i - cx[q], j - cy[q], k - cz[q]};
          bool open = false, wall = false;
          for (int d = 0; d < 3; ++d) {
            if (source[d] >= lo[d] && source[d] <= hi[d])
              continue;
            auto const type = conditions[2 * d + (source[d] > hi[d])];
            open |= IsOpenBoundary(type);
            wall |= type == BoundaryCondition::NoSlipWall;
          }
          // Count a shared diagonal once. No-slip bounces the whole link;
          // a symmetry plane lacks its tangential source across an open face.
          if (open && !wall) {
            if (before)
              outgoing += reader.ReadEscaped(state, i, j, k, q);
            else
              incoming += reader.Read(state, i, j, k, q);
          } else {
            // Full extrapolation also replaces already arrived populations.
            // The post-minus-pre difference cancels every untouched slot.
            known += reader.Read(state, i, j, k, q);
          }
        }
        return {incoming, outgoing, before ? -known : known};
      });
}

void OpenBoundary::SampleSponge(PhysicalPopulationReader reader,
                                MultiFab const& strength,
                                EquilibriumSponge const& sponge, double tau) {
  if (m_mass->patches.empty())
    return;
  if (!m_mass->sums)
    m_mass->sums.emplace();
  auto& sums = *m_mass->sums;
  auto const groups = m_mass->patches.data();
  auto const states = m_distribution.const_arrays();
  auto const coefficients = strength.const_arrays();
  constexpr int width = MassWindow::width;
  sums.source.eval(
      Long(m_mass->patches.size()) * width, sums.absorption,
      [=] AMREX_GPU_DEVICE(Long index) noexcept -> GpuTuple<double> {
        auto const& group = groups[index / width];
        Long const cell = group.first + index % width;
        if (cell >= group.cells.numPts())
          return {0.};
        auto const iv = group.cells.atOffset(cell);
        int const i = iv[0], j = iv[1], k = iv[2];
        double const sigma = coefficients[group.strength](i, j, k);
        if (sigma <= 0.)
          return {0.};
        auto const initial =
            reader.ReadMoments(states[group.local], group.local, i, j, k);
        auto const corrected = sponge.CorrectedMoments(initial, sigma);
        // Type II shifts the BGK equilibrium density as well as adding
        // an explicit source. Sponge collisions use molecular tau.
        return {(corrected.rho - initial.rho) / tau +
                sigma * (sponge.reference_density - corrected.rho)};
      });
  // The next AA advance may launch writers on other CUDA streams.
  Gpu::streamSynchronize();
}

OpenMassTotals OpenBoundary::TakeMass(double volume) {
  AMREX_ALWAYS_ASSERT(m_mass);
  double sums[4]{};
  if (m_mass->sums) {
    auto& totals = *m_mass->sums;
    if (!m_mass->faces.empty()) {
      auto const v = totals.links.value();
      sums[0] = amrex::get<0>(v);
      sums[1] = amrex::get<1>(v);
      sums[2] = amrex::get<2>(v);
    }
    if (!m_mass->patches.empty())
      sums[3] = amrex::get<0>(totals.absorption.value());
    m_mass->sums.reset();
  }
  ParallelDescriptor::ReduceRealSum(sums, 4);
  return {volume * sums[0], volume * sums[1], volume * sums[2],
          volume * sums[3]};
}

OpenBoundary::OpenBoundary(DistributionFab& distribution, Box const& domain,
                           BoundaryConditions const& boundary)
    : m_distribution(distribution) {
  for (int axis = 0; axis < 3; ++axis) {
    m_domain_lo[axis] = domain.smallEnd(axis);
    m_domain_hi[axis] = domain.bigEnd(axis);

    m_face_conditions[2 * axis] = boundary.lo[axis];
    m_face_conditions[2 * axis + 1] = boundary.hi[axis];
  }
  for (int face = 0; face < 6; ++face) {
    auto const state = boundary.State(face);
    m_reference[face] = {
        state.density,
        {state.velocity[0], state.velocity[1], state.velocity[2]}};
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
  if (m_mass)
    SampleMass(post_step_reader, true);
  auto const references = m_reference;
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
  // The interior neighbour is in this FAB and cannot be another extrapolated
  // face. After reflection it is also valid along walls and specular planes.
  auto const extrapolate =
      [=] AMREX_GPU_DEVICE(Array4<Population> const& state,
                           Array4<Population const> const& stored,
                           int local_box, int i, int j, int k, int face,
                           bool wall_edge) noexcept {
        int const axis = face / 2;
        int const offset = face % 2 ? -1 : 1;
        bool const inlet =
            face_conditions[face] == BoundaryCondition::VelocityInlet;
        auto const reference_velocity = references[face].velocity;
        Real const reference_density = references[face].density;
        GpuArray<int, 3> inner_cell{i, j, k};
        inner_cell[axis] += offset;
        Real inner_populations[d3q19::ndir];
        post_step_reader.ReadCell(stored, inner_cell[0], inner_cell[1],
                                  inner_cell[2], inner_populations);
        Moments const inner = post_step_reader.MomentsFrom(
            inner_populations, local_box, inner_cell[0], inner_cell[1],
            inner_cell[2]);
        Real const rho = inlet ? inner.rho : reference_density;
        Real const ux = inlet ? reference_velocity[0] : inner.ux;
        Real const uy = inlet ? reference_velocity[1] : inner.uy;
        Real const uz = inlet ? reference_velocity[2] : inner.uz;
        for (int q = 0; q < d3q19::ndir; ++q) {
          if (wall_edge) {
            // Preserve bounced links, including diagonals crossing both faces.
            GpuArray<int, 3> const direction{cx[q], cy[q], cz[q]};
            if (direction[axis] * offset <= 0)
              continue;
            GpuArray<int, 3> const cell{i, j, k};
            bool bounced = false;
            for (int d = 0; d < 3; ++d) {
              int const source = cell[d] - direction[d];
              bounced |=
                  (source < domain_lo[d] &&
                   face_conditions[2 * d] == BoundaryCondition::NoSlipWall) ||
                  (source > domain_hi[d] &&
                   face_conditions[2 * d + 1] == BoundaryCondition::NoSlipWall);
            }
            if (bounced)
              continue;
          }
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
      if (IsExtrapolated(face_conditions[face_id])) {
        ParallelFor(face, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
          extrapolate(state, stored, local_box, i, j, k, face_id, false);
        });
      } else {
        auto const reference_velocity = references[face_id].velocity;
        Real const reference_density = references[face_id].density;
        ParallelFor(face, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
          for (int q = 0; q < d3q19::ndir; ++q) {
            int const normal_direction = axis == 0   ? cx[q]
                                         : axis == 1 ? cy[q]
                                                     : cz[q];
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
        GpuArray<int, 3> const cell{i, j, k};
        int extrapolated = -1;
        int far_face = -1;
        bool wall = false;
        for (int face = 0; face < 6; ++face) {
          int const d = face / 2;
          if (cell[d] != (face % 2 ? domain_hi[d] : domain_lo[d]))
            continue;
          auto const type = face_conditions[face];
          if (IsExtrapolated(type))
            extrapolated = face;
          if (type == BoundaryCondition::FarField)
            far_face = face;
          wall |= type == BoundaryCondition::NoSlipWall;
        }
        if (extrapolated >= 0 && far_face < 0) {
          extrapolate(state, stored, local_box, i, j, k, extrapolated, wall);
          return;
        }
        auto ambient = references[far_face];
        if (extrapolated >= 0) {
          // Complete the unspecified moment from the touching far field.
          // At a triple corner use both transverse states symmetrically.

          for (int other = 0; other < far_face; ++other) {
            int const d = other / 2;
            if (face_conditions[other] != BoundaryCondition::FarField ||
                cell[d] != (other % 2 ? domain_hi[d] : domain_lo[d]))
              continue;
            ambient.density =
                (ambient.density + references[other].density) * 0.5;
            for (int component = 0; component < 3; ++component)
              ambient.velocity[component] =
                  (ambient.velocity[component] +
                   references[other].velocity[component]) *
                  0.5;
          }
        }
        // At least one far field touches this edge. Each missing direction
        // receives the state of the face it crosses. For a shared diagonal,
        // average the two incoming populations, independent of face order.
        for (int q = 1; q < d3q19::ndir; ++q) {
          GpuArray<int, 3> const velocity{cx[q], cy[q], cz[q]};
          Real sum = 0;
          int count = 0;
          for (int axis = 0; axis < 3; ++axis) {
            int const source = cell[axis] - velocity[axis];
            if (source >= domain_lo[axis] && source <= domain_hi[axis])
              continue;
            int const face = 2 * axis + (source > domain_hi[axis]);
            auto const type = face_conditions[face];
            if (!IsOpenBoundary(type))
              continue;
            auto reference = references[face];
            if (IsExtrapolated(type)) {
              if (type == BoundaryCondition::VelocityInlet)
                reference.density = ambient.density;
              else
                reference.velocity = ambient.velocity;
            }
            auto const u = reference.velocity;
            sum += Equilibrium(weights[q], cx[q], cy[q], cz[q],
                               reference.density, u[0], u[1], u[2]);
            ++count;
          }
          if (count == 0)
            continue;
          bool reflection_owned = false;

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
                !IsSpecular(face_conditions[face_id]) ||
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
          store_population(state, i, j, k, q, sum / count);
        }
      });
    }
  }
  if (m_mass)
    SampleMass(post_step_reader, false);
}

} // namespace lbm3d
