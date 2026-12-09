#include "LBM3D.H"
#include "AAWorkPlan.H"
#include "HaloExchange.H"
#include "InitialStateWriter.H"
#include "LegacySpongeProfile.H"
#include "OpenBoundary.H"
#include "PhysicalPopulationValidation.H"
#include "PhysicalPopulations.H"
#include "WallBoundary.H"

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_Math.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Periodicity.H>
#include <AMReX_Print.H>

#include <D3Q19.H>
#include <SpongeData.H>

#include <array>
#include <stdexcept>
#include <string>

using namespace amrex;

namespace lbm3d {

namespace {

std::shared_ptr<MultiFab> BuildLegacySpongeStrength(
    DistributionFab const& distribution, Geometry const& geometry,
    BoundaryConditions const& boundary, SpongeStrengths const& strengths) {
  Box const domain = geometry.Domain();
  LegacySpongeProfile profile;
  profile.lo_x = domain.smallEnd(0);
  profile.hi_x = domain.bigEnd(0);
  profile.inlet_width = boundary.inlet_sponge_width_cells;
  profile.outlet_width = boundary.outlet_sponge_width_cells;
  profile.inlet_strength = strengths.inlet;
  profile.outlet_strength = strengths.outlet;
  SpongeDefinition definition;
  if (profile.inlet_width > 0 && profile.inlet_strength > 0.0) {
    Box region = domain;
    region.setBig(0, domain.smallEnd(0) + profile.inlet_width - 1);
    definition.regions.push_back({region, 0, false, profile.inlet_strength});
  }
  if (profile.outlet_width > 0 && profile.outlet_strength > 0.0) {
    Box region = domain;
    region.setSmall(0, domain.bigEnd(0) - profile.outlet_width + 1);
    definition.regions.push_back({region, 0, true, profile.outlet_strength});
  }
  if (definition.regions.empty()) {
    return {};
  }
  SpongeLayout const layout =
      BuildSpongeLayout(distribution.boxArray(), definition);
  amrex::Vector<int> owners;
  owners.reserve(layout.parent_boxes.size());
  for (int parent : layout.parent_boxes) {
    owners.push_back(distribution.DistributionMap()[parent]);
  }
  auto field = std::make_shared<MultiFab>(layout.boxes,
                                          DistributionMapping(owners), 1, 0);
  for (MFIter mfi(*field, false); mfi.isValid(); ++mfi) {
    auto const values = (*field)[mfi].array();
    ParallelFor(mfi.validbox(),
                [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                  values(i, j, k, 0) = profile.Strength(i);
                });
  }
  Gpu::streamSynchronize();
  return field;
}

void ValidateSpongeStrength(MultiFab const& strength) {
  auto const values = strength.const_arrays();
  Long invalid_cells = ParReduce(
      TypeList<ReduceOpSum>{}, TypeList<Long>{}, strength, IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> GpuTuple<Long> {
        Real const value = values[box](i, j, k, 0);
        return {Math::isfinite(value) && value >= 0.0 ? Long(0) : Long(1)};
      });
  ParallelDescriptor::ReduceLongSum(invalid_cells);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      invalid_cells == 0,
      "Sponge strength field contains nonfinite or negative coefficients; "
      "regenerate the case package or correct CaseDefinition.sponge_strength.");
}

} // namespace

void InitialStateWriter::FillFromMacroField(
    amrex::MultiFab const& macro_field) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !m_filled && macro_field.nComp() == 4 && macro_field.nGrow() == 0 &&
          macro_field.boxArray() == m_distribution.boxArray() &&
          macro_field.DistributionMap() == m_distribution.DistributionMap(),
      "Initial macro field layout must match the distribution layout.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      macro_field.arena()->isHostAccessible(),
      "Initial macro field must use a host-accessible Arena; allocate it "
      "with amrex::The_Cpu_Arena() before FillFromMacroField.");
  m_filled = true;
  amrex::GpuArray<amrex::Real, d3q19::ndir> weights{};
  amrex::GpuArray<int, d3q19::ndir> cx{};
  amrex::GpuArray<int, d3q19::ndir> cy{};
  amrex::GpuArray<int, d3q19::ndir> cz{};
  FillStencil(weights, cx, cy, cz);
  amrex::Gpu::DeviceVector<amrex::Real> device_macro;
  for (amrex::MFIter mfi(m_distribution, false); mfi.isValid(); ++mfi) {
    auto const& host_fab = macro_field[mfi];
    amrex::Box const& box = mfi.validbox();
    auto const points = box.numPts();
    device_macro.resize(4 * points);
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, host_fab.dataPtr(),
                     host_fab.dataPtr() + 4 * points, device_macro.begin());
    auto const* values = device_macro.data();
    auto const f = m_distribution[mfi].array();
    auto const lo = box.smallEnd();
    int const nx = box.length(0);
    int const ny = box.length(1);
    auto const force_impulse = m_force_impulse;
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      amrex::Long const index =
          static_cast<amrex::Long>(i - lo[0]) +
          static_cast<amrex::Long>(nx) *
              ((j - lo[1]) + static_cast<amrex::Long>(ny) * (k - lo[2]));
      Moments const macro{values[index], values[points + index],
                          values[2 * points + index],
                          values[3 * points + index]};
      StoreEquilibrium(f, i, j, k, macro, force_impulse, weights, cx, cy, cz);
    });
    amrex::Gpu::streamSynchronize();
  }
}

void LBM3D::InitData() {
  if (m_init_started) {
    throw std::logic_error(
        "LBM3D is already initialized; create a new solver instance.");
  }
  m_init_started = true;
  // Upload the fixed D3Q19 stencil once for this level.
  std::array<Real, d3q19::ndir> weights{};
  for (int q = 0; q < d3q19::ndir; ++q) {
    weights[q] = Real(lbm3d::d3q19::weight_numerators[q]) /
                 Real(lbm3d::d3q19::weight_denominator);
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

  DefineState();
  if (!m_sponge_strength) {
    m_sponge_strength = BuildLegacySpongeStrength(
        m_distribution, m_geometry, m_boundary, m_legacy_sponge_strengths);
  }
  if (m_sponge_strength) {
    ValidateSpongeStrength(*m_sponge_strength);
  }
  m_aa_plan = std::make_unique<detail::AAWorkPlan>();
  BuildSpongePatchPlan();
  // The distribution owns its box layout; exchange plans keep derived tags.
  m_grid_layout = {};
  ValidateInitialState();
  m_initialized = true;
}

void LBM3D::ValidateInitialState() const {
  Long invalid_cells = detail::CountInvalidPhysicalCells(
      m_distribution, CurrentPhysicalReader(), detail::NoCoveredCells{});
  ParallelDescriptor::ReduceLongSum(invalid_cells);
  if (invalid_cells != 0) {
    throw std::runtime_error(
        "LBM3D initial state has nonfinite values, nonpositive density, or "
        "nonpositive populations. invalid_cells=" +
        std::to_string(invalid_cells) +
        "; check the initial density and velocity supplied by the case.");
  }
}

void LBM3D::DefineState() {
  auto const& ba = m_grid_layout.boxes;
  auto const& mapping = m_grid_layout.mapping;
  m_distribution.define(ba, mapping, d3q19::ndir, nghost);
  amrex::Print() << "LBM_STORAGE mode=aa f_ncomp=" << m_distribution.nComp()
                 << " f_ngrow=" << m_distribution.nGrow()
                 << " f_bytes=" << sizeof(Population)
                 << " f_representation=" << population_representation
                 << " macro_ncomp=0 macro_ngrow=0\n";
  IntVect period(0);
  bool has_wall = false;
  bool has_open = false;
  for (int d = 0; d < 3; ++d) {
    if (m_boundary.lo[d] == BoundaryCondition::Periodic) {
      period[d] = m_geometry.Domain().length(d);
    } else if (m_boundary.lo[d] == BoundaryCondition::NoSlipWall) {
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
                                   "CaseDefinition initial_condition must "
                                   "fill the initial state with "
                                   "InitialStateWriter::Fill or "
                                   "FillFromMacroField.");
}

} // namespace lbm3d
