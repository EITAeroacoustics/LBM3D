#include "LBM3D.H"
#include <MpiProfile.H>
#include "AAWorkPlan.H"
#include "HaloExchange.H"
#include "MassReduction.H"
#include "OpenBoundary.H"
#include "PhysicalPopulations.H"
#include "PopulationStepCorrection.H"
#include "ReflectingBoundary.H"
#include "ChannelWall.H"
#include "SpongeForceMask.H"

#include <BoundaryGridValidation.H>
#include <RefinementBoxLimits.H>
#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_Gpu.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>

#include <cmath>
#include <limits>
#include <utility>

using namespace amrex;

namespace lbm3d {

namespace {

bool ValidGridBoxes(BoxArray const& boxes, Box const& domain, bool complete) {
  if (boxes.empty() || !boxes.isDisjoint())
    return false;
  auto const bounds = boxes.minimalBox();
  if (!complete)
    return domain.contains(bounds);
  // Only count a disjoint union inside a representable complete domain.
  return bounds == domain && grid::CanRefine(domain, 1) &&
         boxes.numPts() == domain.numPts();
}

} // namespace

LBM3D::LevelGrid::LevelGrid(Geometry const& geom, GridLayout& input,
                            char const* complete_domain_error)
    : geometry(geom), layout(input),
      complete_checked(complete_domain_error != nullptr) {
  if (complete_checked)
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        ValidGridBoxes(layout.boxes, geometry.Domain(), true),
        complete_domain_error);
}

Real LBM3D::CheckedRelaxationTime(Real nu, Geometry const& geometry) {
  auto const cell_size = geometry.CellSizeArray();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      std::isfinite(cell_size[0]) && cell_size[0] > Real(0.0) &&
          std::isfinite(cell_size[1]) && cell_size[1] > Real(0.0) &&
          std::isfinite(cell_size[2]) && cell_size[2] > Real(0.0),
      "LBM3D requires positive finite cell spacing in x, y and z.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      std::abs(cell_size[1] / cell_size[0] - 1.0) < 1.e-12 &&
          std::abs(cell_size[2] / cell_size[0] - 1.0) < 1.e-12,
      "LBM3D requires equal cell spacing in x, y and z.");
  // With c = dx/dt = 1 and cs^2 = 1/3, the physical viscosity is
  //   nu = cs^2 (tau - 1/2) dt = (tau - 1/2) dt / 3.
  // With dt = dx, tau - 1/2 = 3 nu / dx.
  Real const tau = 3.0 * nu / cell_size[0] + 0.5;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      std::isfinite(tau) && tau > Real(0.5),
      "LBM3D relaxation time must be finite and greater than 0.5.");
  return tau;
}

LBM3D::LBM3D(Real nu, PhysicsParameters physics, CaseDefinition case_definition,
             Geometry const& geometry, GridLayout grid_layout)
    : LBM3D(nu, physics, std::move(case_definition),
            LevelGrid(geometry, grid_layout)) {}

LBM3D::LBM3D(Real nu, PhysicsParameters const& physics,
             CaseDefinition&& case_definition, LevelGrid grid)
    : m_initial_condition(std::move(case_definition.initial_condition)),
      m_geometry(grid.geometry), m_grid_layout(std::move(grid.layout)),
      m_boundary(case_definition.boundary), m_relaxation(physics.relaxation),
      m_sponge_strength(std::move(case_definition.sponge_strength)) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_relaxation.Valid(),
      "Smagorinsky Cs must be finite, nonnegative and have a representable "
      "coefficient.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      static_cast<bool>(m_initial_condition),
      "CaseDefinition initial_condition callback is required.");
  if (physics.planar_wall) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !m_sponge_strength,
        "Planar Spalding walls require a sponge-free level.");
    auto const [spalding_layer, law, reflection] = *physics.planar_wall;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !UsesMolecularRelaxation(m_relaxation) && law.Valid() &&
            spalding_layer > 0 && m_grid_layout.covers_domain &&
            ChannelWallValid(m_boundary, m_geometry.Domain().length(1),
                             spalding_layer),
        "wall.model=spalding requires positive Cs, x/z periodicity, y walls "
        "and at least twice the sampling layer in y.");
    m_channel_wall =
        std::make_unique<ChannelWall>(spalding_layer, nu, law, reflection);
  }
  auto const& boxes = m_grid_layout.boxes;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      boxes.ixType().cellCentered(),
      "GridLayout boxes must be cell-centered for D3Q19 populations.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      grid.complete_checked || ValidGridBoxes(boxes, m_geometry.Domain(),
                                              m_grid_layout.covers_domain),
      "GridLayout boxes must be nonempty, disjoint, inside the geometry "
      "domain, and cover it when covers_domain is true.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_grid_layout.mapping.size() == boxes.size(),
      "GridLayout mapping must assign one MPI rank to every grid box.");
  int const ranks = ParallelDescriptor::NProcs();
  for (int owner : m_grid_layout.mapping.ProcessorMap()) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        owner >= 0 && owner < ranks,
        "GridLayout mapping contains a rank outside this MPI job.");
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      std::isfinite(nu) && nu > Real(0.0),
      "Solver viscosity nu must be finite and positive.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      BoundaryConfigurationValid(m_boundary),
      "CaseDefinition boundary must pair periodic, no-slip or symmetry faces "
      "on each axis, or y/z far-field faces; x may pair a velocity inlet "
      "with a density outlet, whose side faces cannot be no-slip.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      BoundaryDomainValid(m_boundary, m_geometry.Domain()),
      "The x inlet/outlet axis needs at least three cells; each y/z "
      "far-field axis needs at least two distinct boundary cells.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      BoundaryLayoutValid(m_boundary, m_geometry.Domain(), boxes),
      "An x inlet/outlet face needs at least two cells along x in every "
      "touching grid box; increase blocking_factor or max_grid_size.");
  for (int d = 0; d < 3; ++d) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        (m_boundary.lo[d] == BoundaryCondition::Periodic) ==
            m_geometry.isPeriodic(d),
        "CaseDefinition periodic boundary must match geometry.is_periodic.");
  }
  bool const has_open_boundary = HasOpenBoundary(m_boundary);
  if (has_open_boundary) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        OpenBoundaryValuesValid(m_boundary),
        "Open-boundary reference velocity and density must be finite, with "
        "|u|<0.3 and rho>0.");
  }
  m_boundary.ResolveFaces();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      BodyForceFinite(case_definition.uniform_body_force),
      "CaseDefinition uniform_body_force must be finite.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !has_open_boundary || BodyForceZero(case_definition.uniform_body_force),
      "Open boundaries currently require zero uniform body force.");
  if (m_sponge_strength) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_sponge_strength->boxArray().ixType().cellCentered(),
        "CaseDefinition.sponge_strength must use cell-centered boxes.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_sponge_strength->nComp() == 1 &&
            m_sponge_strength->nGrowVect() == IntVect(0) &&
            !m_sponge_strength->boxArray().empty() &&
            m_sponge_strength->boxArray().isDisjoint(),
        "A sponge field needs nonempty disjoint boxes, one valid-cell "
        "coefficient and no ghost cells.");
#ifdef AMREX_USE_GPU
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_sponge_strength->arena()->isDeviceAccessible(),
        "CaseDefinition.sponge_strength must use a device-accessible Arena.");
#else
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_sponge_strength->arena()->isHostAccessible(),
        "CaseDefinition.sponge_strength must use a host-accessible Arena.");
#endif
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        case_definition.sponge_reference.has_value(),
        "CaseDefinition.sponge_reference is required with sponge_strength.");
    auto const& reference = *case_definition.sponge_reference;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::isfinite(reference.density) && reference.density > 0.0 &&
            PrescribedVelocityValid(reference.velocity),
        "CaseDefinition.sponge_reference needs positive finite density and "
        "finite lattice speed below 0.3.");
    m_equilibrium_sponge.reference_density = reference.density;
    m_equilibrium_sponge.reference_ux = reference.velocity[0];
    m_equilibrium_sponge.reference_uy = reference.velocity[1];
    m_equilibrium_sponge.reference_uz = reference.velocity[2];
  }
  m_dt = m_geometry.CellSize(0);
  m_tau = CheckedRelaxationTime(nu, m_geometry);
  m_force_impulse = {m_dt * case_definition.uniform_body_force.x,
                     m_dt * case_definition.uniform_body_force.y,
                     m_dt * case_definition.uniform_body_force.z};
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      std::isfinite(m_force_impulse[0]) && std::isfinite(m_force_impulse[1]) &&
          std::isfinite(m_force_impulse[2]),
      "Uniform body-force impulse must be finite; reduce the force density "
      "or cell spacing.");
  m_has_body_force = !BodyForceZero(case_definition.uniform_body_force);
}

LBM3D::PlanarWallView LBM3D::LastPlanarWall() const {
  if (!m_channel_wall || !m_channel_wall->LastStress())
    return {};
  return {m_channel_wall->LastStress(), m_channel_wall->TargetBoxes(),
          m_channel_wall->Arrivals()};
}

LBM3D::~LBM3D() = default;

ArrayCapacity LBM3D::HaloCapacity() const {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_initialized && m_halo_exchange,
      "LBM3D must be initialized before querying halo capacity.");
  return m_halo_exchange->StagingCapacity();
}

std::size_t LBM3D::HaloDeviceBytes() const {
  AMREX_ALWAYS_ASSERT(m_initialized && m_halo_exchange);
  return m_halo_exchange->DeviceBytes();
}

std::size_t LBM3D::PlanDeviceBytes() const {
  AMREX_ALWAYS_ASSERT(m_initialized && m_aa_plan && m_halo_exchange);
  auto const& plan = *m_aa_plan;
  auto groups = [](detail::AAWorkBatch const& batch) {
    return batch.regular.size() + batch.absorbed.size();
  };
  auto count = groups(plan.all_cells);
  for (auto const& batch : plan.remote)
    count += groups(batch);
  for (auto const& streams : plan.interior)
    for (auto const& batch : streams)
      count += groups(batch);
  return count * sizeof(detail::AACellGroup) +
         plan.force_mask_offsets.size() * sizeof(int) +
         plan.force_mask_patches.size() * sizeof(SpongeForcePatch) +
         m_sponge_reference.size() * sizeof(amrex::Real) +
         m_stencil.size() * sizeof(detail::PopulationStencil) +
         m_halo_exchange->PlanDeviceBytes() +
         (m_channel_wall ? m_channel_wall->DeviceBytes() : 0) +
         (m_reflecting_boundary ? m_reflecting_boundary->DeviceBytes() : 0) +
         (m_open_boundary ? m_open_boundary->DeviceBytes() : 0);
}

LBM3D::LocalStorage LBM3D::StorageBytes() const {
  AMREX_ALWAYS_ASSERT(m_initialized && m_halo_exchange);
  return {LocalFabBytes(m_distribution), m_halo_exchange->PinnedBytes(),
          m_sponge_strength ? LocalFabBytes(*m_sponge_strength) : 0};
}

DistributionFab const& LBM3D::DistributionState() const {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_initialized, "LBM3D must be initialized before reading its state.");
  return m_distribution;
}

void LBM3D::FillHaloAfterEvenStep() {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_initialized && (m_step % 2) == 1,
      "Forward AA halo refresh requires the state after an even-indexed "
      "step (odd completed-step count).");
  m_halo_exchange->BeginFill();
  m_halo_exchange->Finish();
}

void LBM3D::ApplyNonperiodicBoundaries(bool old_step_even) {
  if (m_channel_wall) {
    m_channel_wall->Apply(m_distribution, old_step_even);
    return;
  }
  if (!m_reflecting_boundary && !m_open_boundary) {
    return;
  }
  if (m_reflecting_boundary) {
    m_reflecting_boundary->Apply(old_step_even);
  }
  if (m_open_boundary) {
    PhysicalPopulationReader post_step_reader(
        m_stencil.data(), old_step_even, m_force_impulse,
        CurrentSpongeForceMask(), m_relaxation);
    m_open_boundary->Apply(old_step_even, post_step_reader);
  }
  // Both modules enqueue on the current stream. Complete their writes
  // before the next AA step can switch collision streams.
  Gpu::streamSynchronize();
}

PhysicalPopulationReader LBM3D::MakePhysicalPopulationReader() const {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_initialized, "LBM3D must be initialized before reading its state.");
  return CurrentPhysicalReader();
}

PhysicalPopulationReader LBM3D::CurrentPhysicalReader() const {
  return {m_stencil.data(), (m_step % 2) != 0, m_force_impulse,
          CurrentSpongeForceMask(), m_relaxation};
}

SpongeForceMask LBM3D::CurrentSpongeForceMask() const {
  if (m_aa_plan->force_mask_offsets.empty()) {
    return {};
  }
  return {m_sponge_strength->const_arrays(),
          m_aa_plan->force_mask_offsets.data(),
          m_aa_plan->force_mask_patches.data()};
}

Real LBM3D::TotalMass() const {
  auto const physical = MakePhysicalPopulationReader();
  auto const arrays = m_distribution.const_arrays();
  auto const local = ParReduce(
      TypeList<ReduceOpSum>{}, TypeList<Real>{}, m_distribution, IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> GpuTuple<Real> {
        Real values[d3q19::ndir];
        physical.ReadCell(arrays[box], i, j, k, values);
        Real mass = 0.0;
        for (int q = 0; q < d3q19::ndir; ++q) {
          mass += values[q];
        }
        return {mass};
      });
  Real mass = local;
  detail::SumCaseIntegral(mass);
  auto const cell_size = m_geometry.CellSizeArray();
  return mass * cell_size[0] * cell_size[1] * cell_size[2];
}

void LBM3D::BeginOpenMass() const {
  AMREX_ALWAYS_ASSERT(m_initialized && m_open_boundary);
  m_open_boundary->BeginMass(*m_aa_plan);
}

OpenMassTotals LBM3D::TakeOpenMass() const {
  AMREX_ALWAYS_ASSERT(m_initialized && m_open_boundary);
  auto const h = m_geometry.CellSizeArray();
  return m_open_boundary->TakeMass(h[0] * h[1] * h[2]);
}

void LBM3D::AdvanceOneStep(PopulationStepCorrection* correction) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_initialized, "LBM3D must be initialized before advancing.");
  // Direct library callers can advance a restored state without a Driver.
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_step < std::numeric_limits<int>::max(),
      "Cannot advance beyond the maximum AA step count.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !m_sponge_strength || correction == nullptr ||
          !correction->RequiresSpongeFreeLevel(),
      "This population step correction requires a sponge-free level: its "
      "postcollision sampling does not include the Type II source term.");
  profile::HostTimer const step_timer(&profile::Metrics::level_s);
  bool const old_step_even = (m_step % 2) == 0;
  auto const physical = CurrentPhysicalReader();
  // A failed correction or exchange can leave AA storage between time levels.
  // Publish the state again only after the entire step completes.
  m_initialized = false;
  // AdvanceAA includes Guo forcing in the collision when body force is set.
  if (m_channel_wall) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !correction,
        "Spalding planar walls cannot be combined with IBM corrections.");
    m_channel_wall->Sample(m_distribution, physical);
  }
  if (correction) {
    correction->Prepare(m_distribution, physical, m_tau, old_step_even);
  }
  if (m_sponge_strength && m_open_boundary && m_open_boundary->TracksMass())
    m_open_boundary->SampleSponge(physical, *m_sponge_strength,
                                  m_equilibrium_sponge, m_tau);
  AdvanceAA(correction, old_step_even);
  ++m_step;
  m_initialized = true;
}

} // namespace lbm3d
