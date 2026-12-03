#include "LBM3D.H"
#include "InitialStateWriter.H"

#include "HaloExchange.H"
#include "OpenBoundary.H"
#include "WallBoundary.H"

#include <AMReX_Gpu.H>
#include <AMReX_Math.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Periodicity.H>
#include <AMReX_Print.H>

#include <D3Q19.H>

#include <array>
#include <utility>

using namespace amrex;

namespace lbm3d {

namespace {

class BaseGrid : private AmrMesh {
public:
  BaseGrid(Geometry const& geometry, AmrInfo const& mesh_info)
      : AmrMesh(geometry, mesh_info) {}

  GridLayout Build() {
    MakeNewGrids(0.0);
    return std::move(m_layout);
  }

private:
  void MakeNewLevelFromScratch(int, Real, BoxArray const& boxes,
                               DistributionMapping const& mapping) override {
    m_layout = {boxes, mapping};
  }

  GridLayout m_layout;
};

Long CountInvalidInitialCells(DistributionFab const& distribution,
                              PhysicalPopulationReader physical) {
  auto const arrays = distribution.const_arrays();
  return ParReduce(TypeList<ReduceOpSum>{}, TypeList<Long>{}, distribution,
                   IntVect(0),
                   [=] AMREX_GPU_DEVICE(int box, int i, int j,
                                        int k) noexcept -> GpuTuple<Long> {
                     Real values[d3q19::ndir];
                     physical.ReadCell(arrays[box], i, j, k, values);
                     auto const moments = physical.MomentsFrom(values);
                     bool const valid = amrex::Math::isfinite(moments.rho) &&
                                        moments.rho > Real(0.0) &&
                                        amrex::Math::isfinite(moments.ux) &&
                                        amrex::Math::isfinite(moments.uy) &&
                                        amrex::Math::isfinite(moments.uz);
                     return {valid ? Long(0) : Long(1)};
                   });
}

} // namespace

void LBM3D::InitData() {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !m_initialized,
      "LBM3D is already initialized; construct a new Driver for another run.");
  // Fixed D3Q19 data is uploaded once before level-zero initialization.
  std::array<Real, d3q19::ndir> weights{};
  for (int q = 0; q < d3q19::ndir; ++q) {
    weights[q] = Real(lbm3d::d3q19::weight_numerators[q]) / Real(36.0);
    m_opposite[q] = lbm3d::d3q19::opposite[q];
  }
  m_weights_device.resize(d3q19::ndir);
  m_cx_device.resize(d3q19::ndir);
  m_cy_device.resize(d3q19::ndir);
  m_cz_device.resize(d3q19::ndir);
  Gpu::copy(Gpu::hostToDevice, weights.begin(), weights.end(),
            m_weights_device.begin());
  Gpu::copy(Gpu::hostToDevice, lbm3d::d3q19::cx.begin(), lbm3d::d3q19::cx.end(),
            m_cx_device.begin());
  Gpu::copy(Gpu::hostToDevice, lbm3d::d3q19::cy.begin(), lbm3d::d3q19::cy.end(),
            m_cy_device.begin());
  Gpu::copy(Gpu::hostToDevice, lbm3d::d3q19::cz.begin(), lbm3d::d3q19::cz.end(),
            m_cz_device.begin());

  if (!m_grid_layout) {
    BaseGrid base_grid(m_geometry, m_mesh_info);
    m_grid_layout = base_grid.Build();
  }
  DefineState();
  m_initialized = true;
  ValidateInitialState();
}

void LBM3D::ValidateInitialState() const {
  Long invalid_cells =
      CountInvalidInitialCells(m_distribution, MakePhysicalPopulationReader());
  ParallelDescriptor::ReduceLongSum(invalid_cells);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      invalid_cells == 0,
      "LBM3D initial state has nonfinite values or nonpositive density.");
}

void LBM3D::DefineState() {
  auto const& ba = m_grid_layout->boxes;
  auto const& mapping = m_grid_layout->mapping;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !ba.empty() && ba.isDisjoint() &&
          m_geometry.Domain().contains(ba.minimalBox()) &&
          (!m_grid_layout->covers_domain ||
           (ba.minimalBox() == m_geometry.Domain() &&
            ba.numPts() == m_geometry.Domain().numPts())),
      "Level grid boxes must be disjoint and cover their declared region.");
  m_distribution.define(ba, mapping, d3q19::ndir, nghost);
  amrex::Print() << "LBM_STORAGE mode=aa f_ncomp=" << m_distribution.nComp()
                 << " f_ngrow=" << m_distribution.nGrow()
                 << " f_bytes=" << sizeof(Population)
                 << " f_representation=" << populationRepresentation
                 << " macro_ncomp=0 macro_ngrow=0\n";
  IntVect period(0);
  bool has_wall = false;
  bool has_open = false;
  for (int d = 0; d < 3; ++d) {
    if (m_boundary.lo[d] == BoundaryCondition::Periodic) {
      period[d] = m_geometry.Domain().length(d);
    } else if (m_boundary.lo[d] == BoundaryCondition::NoSlipWall ||
               m_boundary.hi[d] == BoundaryCondition::NoSlipWall) {
      has_wall = true;
    } else {
      has_open = true;
    }
  }
  m_halo_exchange =
      std::make_unique<HaloExchange>(m_distribution, Periodicity(period));
  if (has_wall) {
    m_wall_boundary = std::make_unique<WallBoundary>(
        m_distribution, m_geometry.Domain(), m_boundary);
  }
  if (has_open) {
    m_open_boundary = std::make_unique<OpenBoundary>(
        m_distribution, m_geometry.Domain(), m_boundary);
  }
  InitialStateWriter writer(m_distribution, m_geometry, m_force_impulse);
  m_initial_condition(writer);
  m_initial_condition = {};
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(writer.IsFilled(),
                                   "CaseDefinition initial_condition must call "
                                   "InitialStateWriter::Fill exactly once.");
}

} // namespace lbm3d
