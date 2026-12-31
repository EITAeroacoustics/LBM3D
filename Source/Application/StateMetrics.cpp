#include "StateMetrics.H"

#include <CompositeMetrics.H>
#include <LBM3D.H>
#include <FixedHierarchyDriver.H>
#include <PhysicalStateDiagnostics.H>

#include <AMReX.H>
#include <AMReX_Print.H>

#include <iomanip>
#include <sstream>
#include <string>

namespace lbm3d {

namespace {

void RequireValidState(PhysicalStateCheck const& result) {
  if (result.Valid()) {
    return;
  }
  std::string const level_detail =
      result.level >= 0 ? " level=" + std::to_string(result.level) : "";
  std::string const first_invalid =
      result.first_located
          ? " first_invalid=" + std::to_string(result.first_cell[0]) + "," +
                std::to_string(result.first_cell[1]) + "," +
                std::to_string(result.first_cell[2]) +
                " q=" + std::to_string(result.first_direction)
          : " first_invalid=not_located";
  amrex::Abort("Final LBM state has nonfinite or nonpositive populations, "
               "or invalid density/velocity. step=" +
               std::to_string(result.step) + level_detail + " invalid_cells=" +
               std::to_string(result.invalid_cells) + first_invalid +
               "; inspect the last step and its boundary or correction "
               "inputs.");
}

} // namespace

void ValidateFinalState(LBM3D const& solver) {
  RequireValidState(CheckPhysicalState(solver));
}

CompositeMoments CheckedCompositeMoments(CompositeStateSampler const& sampler) {
  auto const moments = sampler.Moments();
  if (!moments.Valid()) {
    RequireValidState(sampler.CheckState());
    amrex::Abort("Invalid composite metrics without a located invalid cell.");
  }
  return moments;
}

LevelPayload PrintLevelStorage(LBM3D const& solver, int level,
                               FixedHierarchyDriver const* hierarchy,
                               bool report) {
  auto const local = solver.StorageBytes();
  FixedHierarchyDriver::InterfaceStorage seam{};
  std::size_t interface_device = 0, interface_plan = 0;
  if (hierarchy && level + 1 < hierarchy->LevelCount()) {
    seam = hierarchy->InterfaceBytes(level);
    interface_device = hierarchy->InterfaceDeviceBytes(level);
    interface_plan = hierarchy->InterfacePlanDeviceBytes(level);
  }
  auto const halo_device = solver.HaloDeviceBytes();
  if (report)
    amrex::AllPrint() << "LBM_STORAGE rank="
                      << amrex::ParallelDescriptor::MyProc()
                      << " level=" << level << " aa_bytes=" << local.populations
#ifdef AMREX_USE_GPU
                      << " halo_device_bytes=" << halo_device
                      << " halo_pinned_bytes=" << local.halo_per_space
#else
                      << " halo_host_bytes="
                      << halo_device + local.halo_per_space
#endif
                      << " sponge_bytes=" << local.sponge
                      << " interface_field_bytes=" << seam.fields
#ifdef AMREX_USE_GPU
                      << " interface_device_buffer_bytes=" << interface_device
                      << " interface_pinned_buffer_bytes="
                      << seam.exchange_per_space
#else
                      << " interface_host_buffer_bytes="
                      << interface_device + seam.exchange_per_space
#endif
                      << " odd_links=" << seam.odd_links
                      << " odd_link_bytes=" << seam.odd_bytes
                      << " interface_plan_bytes=" << interface_plan << '\n';
  auto capacity = solver.HaloCapacity();
  if (hierarchy && level + 1 < hierarchy->LevelCount())
    capacity.Add(hierarchy->InterfaceCapacity(level));
  for (auto bytes : {local.populations, local.sponge, seam.fields,
                     seam.odd_bytes, interface_plan})
    capacity.Add({0, 0, bytes});
  return {local.populations + local.sponge + halo_device + seam.fields +
              interface_device + seam.odd_bytes + interface_plan,
          local.halo_per_space + seam.exchange_per_space, capacity.device,
          capacity.pinned};
}

void PrintMachPeak(int step, double max_ma, MachPeak const& peak) {
  if (peak.level < 0)
    return;
  amrex::Print() << std::setprecision(17) << "LBM_MACH_PEAK step=" << step
                 << " max_ma=" << max_ma << " level=" << peak.level
                 << " level_step=" << peak.level_step << " rank=" << peak.rank
                 << " cell=" << peak.cell[0] << ',' << peak.cell[1] << ','
                 << peak.cell[2] << " position=" << peak.position[0] << ','
                 << peak.position[1] << ',' << peak.position[2] << '\n';
}

double PrintStateMetrics(LBM3D const& solver) {
  PhysicalStateMetrics const metrics = ReducePhysicalStateMetrics(solver);
  if (!metrics.Valid()) {
    std::ostringstream message;
    message << std::setprecision(17)
            << "LBM state has a nonfinite or nonpositive density or "
               "population. step="
            << solver.Step() << " nonfinite=" << metrics.nonfinite
            << " min_rho=" << metrics.min_rho << " min_f=" << metrics.min_f
            << "; inspect collision, boundary and correction inputs.";
    amrex::Abort(message.str());
  }
  amrex::Print() << std::setprecision(17)
                 << "LBM_METRICS step=" << solver.Step()
                 << " time=" << solver.Time()
                 << " cells=" << metrics.valid_cells
                 << " mean_rho=" << metrics.mean_rho
                 << " mean_kinetic=" << metrics.mean_kinetic
                 << " nonfinite=" << metrics.nonfinite
                 << " min_rho=" << metrics.min_rho << " min_f=" << metrics.min_f
                 << " max_ma=" << metrics.max_ma << '\n';
  PrintMachPeak(solver.Step(), metrics.max_ma, metrics.peak);
  auto const h = solver.DomainGeometry().CellSizeArray();
  return metrics.mean_rho * metrics.valid_cells * h[0] * h[1] * h[2];
}

} // namespace lbm3d
