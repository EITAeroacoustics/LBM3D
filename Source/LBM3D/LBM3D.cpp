#include "LBM3D.H"
#include "HaloExchange.H"
#include "WallBoundary.H"

#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <cmath>
#include <utility>

using namespace amrex;

namespace lbm3d {

LBM3D::LBM3D(Real nu, CaseDefinition case_definition,
             std::optional<GridLayout> grid_layout)
    : m_initial_condition(std::move(case_definition.initial_condition)),
      m_grid_layout(std::move(grid_layout)),
      m_boundary(case_definition.boundary) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      static_cast<bool>(m_initial_condition),
      "CaseDefinition initial_condition callback is required.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(max_level == 0,
                                   "LBM3D requires amr.max_level=0.");
  if (m_grid_layout) {
    for (int d = 0; d < 3; ++d) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          geom[0].ProbLo(d) == m_grid_layout->prob_lo[d] &&
              geom[0].ProbHi(d) == m_grid_layout->prob_hi[d],
          "Case package physical geometry does not match runtime inputs.");
    }
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      std::isfinite(nu) && nu > Real(0.0),
      "Solver viscosity nu must be finite and positive.");
  for (int d = 0; d < 3; ++d) {
    bool const periodic = m_boundary.lo[d] == BoundaryCondition::Periodic;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        periodic == (m_boundary.hi[d] == BoundaryCondition::Periodic),
        "Periodic boundary conditions must be paired on each axis.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        periodic == geom[0].isPeriodic(d),
        "CaseDefinition boundary must match geometry.is_periodic.");
  }
  auto const cell_size = geom[0].CellSizeArray();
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
  // The global sum is invariant under the AA population permutation.
  auto const arrays = m_distribution.const_arrays();
  auto const* weights = m_weights_device.data();
  auto const local = ParReduce(
      TypeList<ReduceOpSum>{}, TypeList<Real>{}, m_distribution, IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> GpuTuple<Real> {
        Real mass = 0.0;
        for (int q = 0; q < d3q19::ndir; ++q) {
          mass += DecodePopulation(arrays[box](i, j, k, q), weights[q]);
        }
        return {mass};
      });
  Real mass = local;
  ParallelDescriptor::ReduceRealSum(mass);
  return mass;
}

void LBM3D::AdvanceOneStep() {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_initialized, "LBM3D must be initialized before advancing.");
  if (Verbose()) {
    amrex::Print() << "[Level 0 step " << m_step + 1 << "] ";
    amrex::Print() << "ADVANCE with time = " << m_time << " dt = " << m_dt
                   << std::endl;
  }

  // AdvanceAA includes Guo forcing in the collision when body force is set.
  AdvanceAA();
  m_time += m_dt;
  ++m_step;

  if (Verbose()) {
    amrex::Print() << "[Level 0 step " << m_step << "] ";
    amrex::Print() << "Advanced " << CountCells(0) << " cells" << std::endl;
  }
}

} // namespace lbm3d
