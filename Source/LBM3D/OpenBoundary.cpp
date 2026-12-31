#include <AMReX_BLProfiler.H>
#include "OpenBoundary.H"
#include "LBM3D.H"
#include "AAWorkPlan.H"
#include <AMReX_Reduce.H>
#include "MassReduction.H"
#include <optional>
#include "Equilibrium.H"
#include "PhysicalPopulations.H"
#include "SpecularSource.H"

#include <AMReX_Array4.H>
#include <AMReX_BoxList.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>

#include <array>
#include <vector>

using namespace amrex;

namespace lbm3d {

using OpenGroup = detail::BoundaryGroup<int>;

struct OpenBoundary::MassWindow {
  // Each ReduceData allocates GPU scratch and refers to its own ReduceOps.
  // Construct the pair only on ranks that sample this term in this window.
  struct FaceTotals {
    ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum> boundary;
    ReduceData<double, double, double> links{boundary};
  };
  struct SpongeTotals {
    ReduceOps<ReduceOpSum> source;
    ReduceData<double> absorption{source};
  };
  detail::BoundaryPlan<OpenGroup> patches;
  std::optional<FaceTotals> faces;
  std::optional<SpongeTotals> sponge;
};

OpenBoundary::~OpenBoundary() = default;

std::size_t OpenBoundary::DeviceBytes() const {
  return m_faces.DeviceBytes() + m_far_values.size() * sizeof(Real) +
         (m_mass ? m_mass->patches.DeviceBytes() : 0);
}

void OpenBoundary::BeginMass(detail::AAWorkPlan const& plan) {
  AMREX_ALWAYS_ASSERT(!m_mass);
  m_mass = std::make_unique<MassWindow>();
  std::vector<OpenGroup> groups;
  for (int local = 0; local < plan.sponge_patches.size(); ++local)
    for (auto const& patch : plan.sponge_patches[local])
      OpenGroup::Append(groups, patch.cells, local, patch.strength_box);
  m_mass->patches.Upload(groups);
}

void OpenBoundary::SampleMass(PhysicalPopulationReader reader, bool before) {
  if (m_faces.empty())
    return;
  if (!m_mass->faces)
    m_mass->faces.emplace();
  auto& sums = *m_mass->faces;
  auto const groups = m_faces.Groups();
  auto const states = m_distribution.const_arrays();
  auto const lo = m_domain_lo, hi = m_domain_hi;
  auto const conditions = m_face_conditions;
  auto const masks = detail::face_masks;
  constexpr int width = OpenGroup::width;
  sums.boundary.eval(
      Long(m_faces.size()) * width, sums.links,
      [=] AMREX_GPU_DEVICE(
          Long index) noexcept -> GpuTuple<double, double, double> {
        auto const& group = groups[index / width];
        Long const cell = index - group.first_group * width;
        if (cell >= Long(group.cells.numPts()))
          return {0., 0., 0.};
        auto const [i, j, k] = group.cells(cell);
        auto const state = states[group.local_box];
        unsigned open = 0, wall = 0;
        // Interior groups exclude every crossing face.
        // Only edges and corners need the ownership scan.
        if (group.tag >= 0)
          open = masks[group.tag ^ 1];
        else {
          for (int face = 0; face < 6; ++face) {
            int const d = face / 2;
            int const x = d == 0 ? i : d == 1 ? j : k;
            if (x != (face % 2 ? hi[d] : lo[d]))
              continue;
            if (IsOpenBoundary(conditions[face]))
              open |= masks[face ^ 1];
            if (conditions[face] == BoundaryCondition::NoSlipWall)
              wall |= masks[face ^ 1];
          }
        }
        // Count shared diagonals once. A no-slip face owns the
        // whole link.
        double incoming = 0., outgoing = 0., known = 0.;
        for (int q = 0; q < d3q19::ndir; ++q) {
          if ((open & ~wall) & (1u << q)) {
            if (before)
              outgoing += reader.ReadEscaped(state, i, j, k, q);
            else
              incoming += reader.Read(state, i, j, k, q);
          } else {
            // Full extrapolation also replaces already arrived
            // populations. The post-minus-pre difference cancels
            // every untouched slot.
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
  if (!m_mass->sponge)
    m_mass->sponge.emplace();
  auto& sums = *m_mass->sponge;
  auto const groups = m_mass->patches.Groups();
  auto const states = m_distribution.const_arrays();
  auto const coefficients = strength.const_arrays();
  constexpr int width = OpenGroup::width;
  sums.source.eval(
      Long(m_mass->patches.size()) * width, sums.absorption,
      [=] AMREX_GPU_DEVICE(Long index) noexcept -> GpuTuple<double> {
        auto const& group = groups[index / width];
        Long const cell = index - group.first_group * width;
        if (cell >= Long(group.cells.numPts()))
          return {0.};
        auto const [i, j, k] = group.cells(cell);
        double const sigma = coefficients[group.tag](i, j, k);
        if (sigma <= 0.)
          return {0.};
        double rho = 0.;
        for (int q = 0; q < d3q19::ndir; ++q)
          rho += reader.Read(states[group.local_box], i, j, k, q);
        double const corrected = sponge.CorrectedDensity(rho, sigma);
        // Type II shifts the BGK equilibrium density as well as adding
        // an explicit source. Sponge collisions use molecular tau.
        return {(corrected - rho) / tau +
                sigma * (sponge.reference_density - corrected)};
      });
  // The next AA advance may launch writers on other CUDA streams.
  Gpu::streamSynchronize();
}

OpenMassTotals OpenBoundary::TakeMass(double volume) {
  AMREX_ALWAYS_ASSERT(m_mass);
  std::array<double, 4> sums{};
  if (m_mass->faces) {
    auto const v = m_mass->faces->links.value();
    sums[0] = amrex::get<0>(v);
    sums[1] = amrex::get<1>(v);
    sums[2] = amrex::get<2>(v);
  }
  if (m_mass->sponge)
    sums[3] = amrex::get<0>(m_mass->sponge->absorption.value());
  m_mass->sponge.reset();
  m_mass->faces.reset();
  detail::SumCaseIntegral(sums);
  return {volume * sums[0], volume * sums[1], volume * sums[2],
          volume * sums[3]};
}

namespace {
detail::PopulationStencil const& OpenStencil() {
  static auto const stencil = detail::MakePopulationStencil();
  return stencil;
}

// Straight velocity plane, including a specular edge after reflection.
// The 14 known directions fix density via mass minus inward momentum.
// Project their non-equilibrium stress onto the second-order Hermite basis
// (Latt et al., Phys. Rev. E 77, 056703), retaining our cubic equilibrium.
template <class Store>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE void
RegularizedInlet(PhysicalPopulationReader const& reader,
                 Array4<Population const> const& stored,
                 Array4<Population> const& state, int i, int j, int k, int axis,
                 int inward, GpuArray<Real, 3> const& u, Store const& store) {
  constexpr auto cx = d3q19::cx;
  constexpr auto cy = d3q19::cy;
  constexpr auto cz = d3q19::cz;
  constexpr auto weights = d3q19::weight_numerators;
  Real known[d3q19::ndir];
  Real sum = 0;
  for (int q = 0; q < d3q19::ndir; ++q) {
    int const normal = inward * (axis == 0 ? cx[q] : axis == 1 ? cy[q] : cz[q]);
    // Do not read an unfilled incoming AA slot. The opposite pair has
    // identical second moments, so count the outgoing residual twice.
    known[q] = normal > 0 ? 0 : reader.Read(stored, i, j, k, q);
    sum += (1 - normal) * known[q];
  }
  Real const rho = sum / (1 - inward * u[axis]);
  Real xx = 0, yy = 0, zz = 0, xy = 0, xz = 0, yz = 0;
  Real equilibrium[d3q19::ndir];
  for (int q = 0; q < d3q19::ndir; ++q) {
    Real const w = Real(weights[q]) / d3q19::weight_denominator;
    equilibrium[q] = Equilibrium(w, cx[q], cy[q], cz[q], rho, u[0], u[1], u[2]);
    int const normal = inward * (axis == 0 ? cx[q] : axis == 1 ? cy[q] : cz[q]);
    Real const h = (1 - normal) * (known[q] - equilibrium[q]);
    xx += h * cx[q] * cx[q];
    yy += h * cy[q] * cy[q];
    zz += h * cz[q] * cz[q];
    xy += h * cx[q] * cy[q];
    xz += h * cx[q] * cz[q];
    yz += h * cy[q] * cz[q];
  }
  Real const trace_term = (xx + yy + zz) / 3;
  for (int q = 0; q < d3q19::ndir; ++q) {
    Real const w = Real(weights[q]) / d3q19::weight_denominator;
    Real const projection =
        xx * cx[q] * cx[q] + yy * cy[q] * cy[q] + zz * cz[q] * cz[q] +
        2 * (xy * cx[q] * cy[q] + xz * cx[q] * cz[q] + yz * cy[q] * cz[q]);
    store(state, i, j, k, q,
          equilibrium[q] + 4.5 * w * (projection - trace_term));
  }
}

// Fixed-density plane. Use the nine arrived, in-plane populations before
// overwriting any AA slot. Feed back only a scalar from the inner residual,
// never its full kinetic state. See Benchmarks/CurvedWMLES/outlet.md.
AMREX_GPU_DEVICE AMREX_FORCE_INLINE GpuArray<Real, 3>
OutletVelocity(PhysicalPopulationReader const& reader,
               Array4<Population const> const& stored, int i, int j, int k,
               int axis, int outward, Real rho, Moments const& inner,
               Real const* populations) {
  constexpr auto cx = d3q19::cx;
  constexpr auto cy = d3q19::cy;
  constexpr auto cz = d3q19::cz;
  constexpr auto weights = d3q19::weight_numerators;
  Real mass = 0, bulk = 0;
  GpuArray<Real, 3> momentum{};
  for (int q = 0; q < d3q19::ndir; ++q) {
    int const normal = axis == 0 ? cx[q] : axis == 1 ? cy[q] : cz[q];
    int const tangent2 =
        cx[q] * cx[q] + cy[q] * cy[q] + cz[q] * cz[q] - normal * normal;
    Real const w = Real(weights[q]) / d3q19::weight_denominator;
    if (normal == 0) {
      Real const delta = reader.Read(stored, i, j, k, q) -
                         Equilibrium(w, cx[q], cy[q], cz[q], rho, inner.ux,
                                     inner.uy, inner.uz);
      mass += delta;
      momentum[0] += cx[q] * delta;
      momentum[1] += cy[q] * delta;
      momentum[2] += cz[q] * delta;
    }
    // Q_nntt + Pi_tt/2 has no deviatoric second-order projection.
    Real const residual =
        populations[q] - Equilibrium(w, cx[q], cy[q], cz[q], inner.rho,
                                     inner.ux, inner.uy, inner.uz);
    bulk += tangent2 * (normal * normal + 0.5) * residual;
  }
  momentum[axis] = outward * (mass - 0.2 * (inner.rho - rho) - 0.5 * bulk);
  return {inner.ux + momentum[0] / rho, inner.uy + momentum[1] / rho,
          inner.uz + momentum[2] / rho};
}

void PrepareFarField(Real* values, GpuArray<detail::OpenFaceState, 6> refs,
                     detail::PopulationStencil stencil) {
  ParallelFor(30, [=] AMREX_GPU_DEVICE(int n) noexcept {
    constexpr auto outgoing = d3q19::outgoing_face_directions;
    int const face = n / 5;
    int const q = stencil.opposite[outgoing[face][n % 5]];
    auto const& ref = refs[face];
    values[n] = Equilibrium(stencil.weights[q], stencil.cx[q], stencil.cy[q],
                            stencil.cz[q], ref.density, ref.velocity[0],
                            ref.velocity[1], ref.velocity[2]);
  });
}
} // namespace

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
  auto const planes = detail::BoundaryFaces(domain);
  bool has_far = false;
  std::vector<OpenGroup> groups;
  for (MFIter mfi(distribution, false); mfi.isValid(); ++mfi) {
    int const local = mfi.LocalIndex();
    Box const& fab_box = distribution.boxArray()[mfi.index()];
    std::array<Box, 6> faces;
    bool has_open_face = false;
    for (int face_id = 0; face_id < 6; ++face_id) {
      BoundaryCondition const condition = m_face_conditions[face_id];
      if (!IsOpenBoundary(condition) && !IsReflectingBoundary(condition)) {
        continue;
      }
      faces[face_id] = planes[face_id] & fab_box;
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
      if (interior.ok() &&
          m_face_conditions[first] == BoundaryCondition::FarField)
        has_far = true;
      OpenGroup::Append(groups, interior, local, first);
    }
    for (Box const& edge : removeOverlap(intersections)) {
      OpenGroup::Append(groups, edge, local, -1);
    }
  }
  m_faces.Upload(groups);
  if (has_far) {
    // Evaluate on device to retain the kernel's FP64 contraction rules.
    m_far_values.resize(6 * 5, amrex::GrowthStrategy::Exact);
    PrepareFarField(m_far_values.data(), m_reference, OpenStencil());
    Gpu::streamSynchronize();
  }
}

void OpenBoundary::Apply(bool old_step_even,
                         PhysicalPopulationReader post_step_reader) {
  BL_PROFILE("LBM.OpenBoundary::Apply");
  if (m_faces.empty()) {
    return;
  }
  if (m_mass)
    SampleMass(post_step_reader, true);
  auto const references = m_reference;
  auto const* far_values = m_far_values.data();
  auto const& stencil = OpenStencil();
  auto const weights = stencil.weights;
  auto const cx = stencil.cx;
  auto const cy = stencil.cy;
  auto const cz = stencil.cz;
  auto const opposite = stencil.opposite;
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
  auto const close_plane =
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
        if (inlet && !wall_edge) {
          RegularizedInlet(post_step_reader, stored, state, i, j, k, axis,
                           offset, reference_velocity, store_population);
          return;
        }
        GpuArray<int, 3> inner_cell{i, j, k};
        inner_cell[axis] += offset;
        Real inner_populations[d3q19::ndir];
        post_step_reader.ReadCell(stored, inner_cell[0], inner_cell[1],
                                  inner_cell[2], inner_populations);
        Moments const inner = post_step_reader.MomentsFrom(
            inner_populations, local_box, inner_cell[0], inner_cell[1],
            inner_cell[2]);
        if (!wall_edge) {
          auto const u =
              OutletVelocity(post_step_reader, stored, i, j, k, axis, -offset,
                             reference_density, inner, inner_populations);
          for (int q = 0; q < d3q19::ndir; ++q)
            store_population(state, i, j, k, q,
                             Equilibrium(weights[q], cx[q], cy[q], cz[q],
                                         reference_density, u[0], u[1], u[2]));
          return;
        }
        Real const rho = inlet ? inner.rho : reference_density;
        Real const ux = inlet ? reference_velocity[0] : inner.ux;
        Real const uy = inlet ? reference_velocity[1] : inner.uy;
        Real const uz = inlet ? reference_velocity[2] : inner.uz;
        for (int q = 0; q < d3q19::ndir; ++q) {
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
  detail::SubmitCells(m_faces, [=] AMREX_GPU_DEVICE(int local_box, int face_id,
                                                    int i, int j,
                                                    int k) noexcept {
    auto const state = states[local_box];
    auto const stored = stored_states[local_box];
    if (face_id >= 0) {
      if (IsExtrapolated(face_conditions[face_id])) {
        close_plane(state, stored, local_box, i, j, k, face_id, false);
        return;
      }
      constexpr auto outgoing = d3q19::outgoing_face_directions;
      for (int link = 0; link < 5; ++link) {
        int const q = opposite[outgoing[face_id][link]];
        store_population(state, i, j, k, q, far_values[face_id * 5 + link]);
      }
      return;
    }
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
      close_plane(state, stored, local_box, i, j, k, extrapolated, wall);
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
        ambient.density = (ambient.density + references[other].density) * 0.5;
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
        sum += Equilibrium(weights[q], cx[q], cy[q], cz[q], reference.density,
                           u[0], u[1], u[2]);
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
  if (m_mass)
    SampleMass(post_step_reader, false);
}

} // namespace lbm3d
