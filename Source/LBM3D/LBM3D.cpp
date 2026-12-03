#include "LBM3D.H"
#include "HaloExchange.H"
#include "OpenBoundary.H"
#include "PopulationStepCorrection.H"
#include "WallBoundary.H"

#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <cmath>
#include <cstdint>
#include <utility>

using namespace amrex;

namespace lbm3d {

LBM3D::LBM3D(Real nu, CaseDefinition case_definition, Geometry const& geometry,
             AmrInfo const& mesh_info, std::optional<GridLayout> grid_layout)
    : m_initial_condition(std::move(case_definition.initial_condition)),
      m_geometry(geometry), m_mesh_info(mesh_info),
      m_grid_layout(std::move(grid_layout)),
      m_boundary(case_definition.boundary) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      static_cast<bool>(m_initial_condition),
      "CaseDefinition initial_condition callback is required.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_mesh_info.max_level == 0,
                                   "Each LBM3D level requires max_level=0.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      std::isfinite(nu) && nu > Real(0.0),
      "Solver viscosity nu must be finite and positive.");
  for (int d = 0; d < 3; ++d) {
    bool const periodic = m_boundary.lo[d] == BoundaryCondition::Periodic;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        periodic == (m_boundary.hi[d] == BoundaryCondition::Periodic),
        "Periodic boundary conditions must be paired on each axis.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        periodic == m_geometry.isPeriodic(d),
        "CaseDefinition boundary must match geometry.is_periodic.");
  }
  bool const open_x = m_boundary.lo[0] == BoundaryCondition::VelocityInlet &&
                      m_boundary.hi[0] == BoundaryCondition::PressureOutlet;
  bool has_open = false;
  for (int d = 0; d < 3; ++d) {
    has_open |= m_boundary.lo[d] == BoundaryCondition::VelocityInlet ||
                m_boundary.lo[d] == BoundaryCondition::PressureOutlet ||
                m_boundary.hi[d] == BoundaryCondition::VelocityInlet ||
                m_boundary.hi[d] == BoundaryCondition::PressureOutlet;
  }
  if (has_open) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        open_x && m_boundary.lo[1] == BoundaryCondition::Periodic &&
            m_boundary.lo[2] == BoundaryCondition::Periodic,
        "Open boundaries require x-low velocity inlet, x-high pressure outlet, "
        "and periodic y/z.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::isfinite(m_boundary.inlet_velocity[0]) &&
            std::isfinite(m_boundary.inlet_velocity[1]) &&
            std::isfinite(m_boundary.inlet_velocity[2]) &&
            m_boundary.inlet_velocity[0] * m_boundary.inlet_velocity[0] +
                    m_boundary.inlet_velocity[1] *
                        m_boundary.inlet_velocity[1] +
                    m_boundary.inlet_velocity[2] *
                        m_boundary.inlet_velocity[2] <
                0.09 &&
            std::isfinite(m_boundary.outlet_density) &&
            m_boundary.outlet_density > 0.0,
        "Open-boundary inlet velocity and outlet density must be finite, with "
        "|u|<0.3 and rho>0.");
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_boundary.inlet_sponge_width_cells >= 0 &&
          m_boundary.outlet_sponge_width_cells >= 0 &&
          (has_open || (m_boundary.inlet_sponge_width_cells == 0 &&
                        m_boundary.outlet_sponge_width_cells == 0)) &&
          std::int64_t{m_boundary.inlet_sponge_width_cells} +
                  m_boundary.outlet_sponge_width_cells <
              m_geometry.Domain().length(0),
      "Open-boundary sponge widths must be nonnegative and fit the "
      "streamwise domain.");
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
      std::isfinite(case_definition.uniform_body_force.x) &&
          std::isfinite(case_definition.uniform_body_force.y) &&
          std::isfinite(case_definition.uniform_body_force.z),
      "CaseDefinition uniform_body_force must be finite.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !has_open || (case_definition.uniform_body_force.x == 0.0 &&
                    case_definition.uniform_body_force.y == 0.0 &&
                    case_definition.uniform_body_force.z == 0.0),
      "Open boundaries currently require zero uniform body force.");
  m_force_impulse = {m_dt * case_definition.uniform_body_force.x,
                     m_dt * case_definition.uniform_body_force.y,
                     m_dt * case_definition.uniform_body_force.z};
  m_has_body_force = case_definition.uniform_body_force.x != 0.0 ||
                     case_definition.uniform_body_force.y != 0.0 ||
                     case_definition.uniform_body_force.z != 0.0;
}

LBM3D::~LBM3D() = default;

PhysicalPopulationReader LBM3D::MakePhysicalPopulationReader() const {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_initialized, "LBM3D must be initialized before reading its state.");
  return {m_weights_device.data(), m_cx_device.data(), m_cy_device.data(),
          m_cz_device.data(),      m_opposite,         (m_step % 2) != 0,
          m_force_impulse};
}

Real LBM3D::TotalMass() const {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_initialized, "LBM3D must be initialized before reading its state.");
  auto const arrays = m_distribution.const_arrays();
  auto const physical = MakePhysicalPopulationReader();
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
  return mass;
}

void LBM3D::AdvanceOneStep(PopulationStepCorrection* correction) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_initialized, "LBM3D must be initialized before advancing.");
  if (m_mesh_info.verbose > 0) {
    amrex::Print() << "[Level 0 step " << m_step + 1 << "] ";
    amrex::Print() << "ADVANCE with time = " << m_time << " dt = " << m_dt
                   << std::endl;
  }

  // AdvanceAA includes Guo forcing in the collision when body force is set.
  if (correction) {
    correction->Prepare(m_distribution, MakePhysicalPopulationReader(), m_tau);
  }
  AdvanceAA(correction);
  m_time += m_dt;
  ++m_step;

  if (m_mesh_info.verbose > 0) {
    amrex::Print() << "[Level 0 step " << m_step << "] ";
    amrex::Print() << "Advanced " << m_distribution.boxArray().numPts()
                   << " cells" << std::endl;
  }
}

} // namespace lbm3d
