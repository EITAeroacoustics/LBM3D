#include "LBM3D.H"
#include "AAWorkPlan.H"
#include "HaloExchange.H"
#include "InitialStateWriter.H"
#include "OpenBoundary.H"
#include "PhysicalPopulationValidation.H"
#include "PhysicalPopulations.H"
#include "WallBoundary.H"

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_Gpu.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Periodicity.H>
#include <AMReX_Print.H>

#include <D3Q19.H>

#include <array>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace amrex;

namespace lbm3d {

namespace {

void AppendAACellGroups(std::vector<detail::AACellGroup>& groups,
                        Box const& box, int local_box) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      box.numPts() <= std::numeric_limits<int>::max(),
      "An AA grid region exceeds the supported cell-index range.");
  int const cell_count = static_cast<int>(box.numPts());
  for (Long first_cell = 0; first_cell < cell_count;
       first_cell += detail::aa_group_size) {
    groups.push_back({local_box, static_cast<int>(first_cell), cell_count,
                      box.smallEnd(0), box.smallEnd(1), box.smallEnd(2),
                      box.length(0), box.length(1)});
  }
}

void UploadAACellGroups(std::vector<detail::AACellGroup> const& host,
                        Gpu::DeviceVector<detail::AACellGroup>& device) {
  device.resize(host.size());
  if (!host.empty()) {
    Gpu::copy(Gpu::hostToDevice, host.begin(), host.end(), device.begin());
  }
}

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
                     return {detail::ValidPhysicalCell(values, physical)
                                 ? Long(0)
                                 : Long(1)};
                   });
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
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !m_initialized,
      "LBM3D is already initialized; create a new solver instance.");
  // Fixed D3Q19 data is uploaded once before level-zero initialization.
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

  if (!m_grid_layout) {
    BaseGrid base_grid(m_geometry, m_mesh_info);
    m_grid_layout = base_grid.Build();
  }
  DefineState();
  m_aa_plan = std::make_unique<detail::AAWorkPlan>();
  // The distribution owns its box layout; exchange plans keep derived tags.
  m_grid_layout.reset();
  m_initialized = true;
  ValidateInitialState();
}

void LBM3D::ValidateInitialState() const {
  Long invalid_cells =
      CountInvalidInitialCells(m_distribution, MakePhysicalPopulationReader());
  ParallelDescriptor::ReduceLongSum(invalid_cells);
  if (invalid_cells != 0) {
    amrex::Abort(
        "LBM3D initial state has nonfinite values, nonpositive density, or "
        "nonpositive populations. invalid_cells=" +
        std::to_string(invalid_cells) +
        "; check the initial density and velocity supplied by the case.");
  }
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
                                   "CaseDefinition initial_condition must call "
                                   "InitialStateWriter::Fill exactly once.");
}

void LBM3D::BuildAACellGroups() {
  std::vector<detail::AACellGroup> groups;
  auto const& boxes = m_distribution.boxArray();
  auto const& local_indices = m_distribution.IndexArray();
  for (int local_box = 0; local_box < static_cast<int>(local_indices.size());
       ++local_box) {
    AppendAACellGroups(groups, boxes[local_indices[local_box]], local_box);
  }
  UploadAACellGroups(groups, m_aa_plan->all_cells);
  m_aa_plan->all_cells_built = true;
}

void LBM3D::BuildAARegionGroups(int interior_stream_count) {
  auto const& local_indices = m_distribution.IndexArray();
  for (int parity = 0; parity < 2; ++parity) {
    auto const& dependencies = m_halo_exchange->Dependencies(parity == 0);
    std::vector<detail::AACellGroup> remote;
    std::vector<std::vector<detail::AACellGroup>> after(interior_stream_count);
    for (int local_box = 0; local_box < static_cast<int>(local_indices.size());
         ++local_box) {
      int const global_box = local_indices[local_box];
      auto const& regions = dependencies[local_box];
      for (Box const& box : regions.remote_send_producers) {
        AppendAACellGroups(remote, box, local_box);
      }
      auto& stream_groups = after[global_box % interior_stream_count];
      for (Box const& box : regions.after_remote_cells) {
        AppendAACellGroups(stream_groups, box, local_box);
      }
    }
    UploadAACellGroups(remote, m_aa_plan->remote_groups[parity]);
    auto& device_after = m_aa_plan->after_groups[parity];
    device_after.resize(interior_stream_count);
    for (int stream = 0; stream < interior_stream_count; ++stream) {
      UploadAACellGroups(after[stream], device_after[stream]);
    }
  }
  m_aa_plan->region_groups_built = true;
}

} // namespace lbm3d
