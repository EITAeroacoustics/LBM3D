#include "LBM3D.H"
#include "AAWorkPlan.H"
#include "HaloExchange.H"
#include "OpenBoundary.H"
#include "PhysicalPopulations.H"
#include "PopulationStepCorrection.H"
#include "WallBoundary.H"

#include <AMReX_Arena.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>

#include <cmath>
#include <cstdint>
#include <utility>

using namespace amrex;

namespace lbm3d {

LBM3D::LBM3D(Real nu, CaseDefinition case_definition, Geometry const& geometry,
             GridLayout grid_layout, SpongeStrengths sponge_strengths)
    : m_initial_condition(std::move(case_definition.initial_condition)),
      m_geometry(geometry), m_grid_layout(std::move(grid_layout)),
      m_boundary(case_definition.boundary),
      m_sponge_strength(std::move(case_definition.sponge_strength)) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      static_cast<bool>(m_initial_condition),
      "CaseDefinition initial_condition callback is required.");
  auto const& boxes = m_grid_layout.boxes;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !boxes.empty() && boxes.isDisjoint() &&
          m_geometry.Domain().contains(boxes.minimalBox()) &&
          (!m_grid_layout.covers_domain ||
           (boxes.minimalBox() == m_geometry.Domain() &&
            boxes.numPts() == m_geometry.Domain().numPts())),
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
  bool const open_x = m_boundary.lo[0] == BoundaryCondition::VelocityInlet &&
                      m_boundary.hi[0] == BoundaryCondition::PressureOutlet;
  bool has_far_field = false;
  for (int d = 0; d < 3; ++d) {
    bool const periodic = m_boundary.lo[d] == BoundaryCondition::Periodic &&
                          m_boundary.hi[d] == BoundaryCondition::Periodic;
    bool const walls = m_boundary.lo[d] == BoundaryCondition::NoSlipWall &&
                       m_boundary.hi[d] == BoundaryCondition::NoSlipWall;
    bool const far_field = d > 0 &&
                           m_boundary.lo[d] == BoundaryCondition::FarField &&
                           m_boundary.hi[d] == BoundaryCondition::FarField;
    has_far_field |= far_field;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        periodic == m_geometry.isPeriodic(d) &&
            (periodic || walls || far_field || (d == 0 && open_x)) &&
            (!open_x || d == 0 || periodic || far_field),
        "CaseDefinition boundary must pair periodic faces or no-slip walls, "
        "or use x-low inlet/x-high outlet with paired y/z far-field faces; "
        "geometry.is_periodic must match.");
  }
  if (open_x || has_far_field || m_sponge_strength) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        OpenBoundaryValuesValid(m_boundary),
        "Open-boundary inlet velocity and outlet density must be finite, with "
        "|u|<0.3 and rho>0.");
  }
  bool const valid_sponge_width =
      m_boundary.inlet_sponge_width_cells >= 0 &&
      m_boundary.outlet_sponge_width_cells >= 0 &&
      (open_x || (m_boundary.inlet_sponge_width_cells == 0 &&
                  m_boundary.outlet_sponge_width_cells == 0)) &&
      std::int64_t{m_boundary.inlet_sponge_width_cells} +
              m_boundary.outlet_sponge_width_cells <
          m_geometry.Domain().length(0);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      valid_sponge_width,
      "Open-boundary sponge widths must be nonnegative and fit the "
      "streamwise domain.");
  if (m_sponge_strength) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_sponge_strength->nComp() == 1 && m_sponge_strength->nGrow() == 0 &&
            !m_sponge_strength->boxArray().empty() &&
            m_sponge_strength->boxArray().isDisjoint() &&
            m_boundary.inlet_sponge_width_cells == 0 &&
            m_boundary.outlet_sponge_width_cells == 0,
        "A precomputed sponge field needs nonempty disjoint boxes, one "
        "valid-cell coefficient and no inlet/outlet sponge widths.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_sponge_strength->arena()->isDeviceAccessible(),
        "CaseDefinition.sponge_strength must use a device-accessible Arena.");
  }
  auto const cell_size = m_geometry.CellSizeArray();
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
  m_dt = cell_size[0];
  m_tau = 3.0 * nu / m_dt + 0.5;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      std::isfinite(m_tau) && m_tau > Real(0.5),
      "LBM3D relaxation time must be finite and greater than 0.5.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      std::isfinite(sponge_strengths.inlet) && sponge_strengths.inlet >= 0.0 &&
          std::isfinite(sponge_strengths.outlet) &&
          sponge_strengths.outlet >= 0.0,
      "Type II sponge strengths dt*chi must be finite and nonnegative.");
  if (open_x) {
    m_legacy_sponge_profile.lo_x = m_geometry.Domain().smallEnd(0);
    m_legacy_sponge_profile.hi_x = m_geometry.Domain().bigEnd(0);
    m_legacy_sponge_profile.inlet_width = m_boundary.inlet_sponge_width_cells;
    m_legacy_sponge_profile.outlet_width = m_boundary.outlet_sponge_width_cells;
    m_legacy_sponge_profile.inlet_strength = sponge_strengths.inlet;
    m_legacy_sponge_profile.outlet_strength = sponge_strengths.outlet;
  }
  m_equilibrium_sponge.reference_density = m_boundary.outlet_density;
  m_equilibrium_sponge.reference_ux = m_boundary.inlet_velocity[0];
  m_equilibrium_sponge.reference_uy = m_boundary.inlet_velocity[1];
  m_equilibrium_sponge.reference_uz = m_boundary.inlet_velocity[2];
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      std::isfinite(case_definition.uniform_body_force.x) &&
          std::isfinite(case_definition.uniform_body_force.y) &&
          std::isfinite(case_definition.uniform_body_force.z),
      "CaseDefinition uniform_body_force must be finite.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !(open_x || has_far_field) ||
          (case_definition.uniform_body_force.x == 0.0 &&
           case_definition.uniform_body_force.y == 0.0 &&
           case_definition.uniform_body_force.z == 0.0),
      "Open boundaries currently require zero uniform body force.");
  m_force_impulse = {m_dt * case_definition.uniform_body_force.x,
                     m_dt * case_definition.uniform_body_force.y,
                     m_dt * case_definition.uniform_body_force.z};
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      std::isfinite(m_force_impulse[0]) && std::isfinite(m_force_impulse[1]) &&
          std::isfinite(m_force_impulse[2]),
      "Uniform body-force impulse must be finite; reduce the force density "
      "or cell spacing.");
  m_has_body_force = case_definition.uniform_body_force.x != 0.0 ||
                     case_definition.uniform_body_force.y != 0.0 ||
                     case_definition.uniform_body_force.z != 0.0;
}

LBM3D::~LBM3D() = default;

void LBM3D::FillCurrentHalo() {
  m_halo_exchange->BeginFill();
  m_halo_exchange->Finish();
}

PhysicalPopulationReader LBM3D::MakePhysicalPopulationReader() const {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_initialized, "LBM3D must be initialized before reading its state.");
  return CurrentPhysicalReader();
}

PhysicalPopulationReader LBM3D::CurrentPhysicalReader() const {
  return {m_weights_device.data(), m_cx_device.data(), m_cy_device.data(),
          m_cz_device.data(),      m_opposite,         (m_step % 2) != 0,
          m_force_impulse};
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
  ParallelDescriptor::ReduceRealSum(mass);
  auto const cell_size = m_geometry.CellSizeArray();
  return mass * cell_size[0] * cell_size[1] * cell_size[2];
}

void LBM3D::AdvanceOneStep(PopulationStepCorrection* correction) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_initialized, "LBM3D must be initialized before advancing.");
  bool const old_step_even = (m_step % 2) == 0;
  auto const physical = CurrentPhysicalReader();
  // A failed correction or exchange can leave AA storage between time levels.
  // Publish the state again only after the entire step completes.
  m_initialized = false;
  // AdvanceAA includes Guo forcing in the collision when body force is set.
  if (correction) {
    correction->Prepare(m_distribution, physical, m_tau, old_step_even);
  }
  AdvanceAA(correction, old_step_even);
  ++m_step;
  m_initialized = true;
}

} // namespace lbm3d
