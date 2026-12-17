#include "ScientificOutput.H"
#include "OutputMask.H"
#include <AMReX_BLProfiler.H>
#include "SamplePlane.H"
#include <LBM3D.H>
#include <Moments.H>
#include <PhysicalPopulations.H>
#include <AMReX_BoxList.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>

namespace lbm3d {
void WriteNativePlane(std::vector<LBM3D const*> const& levels,
                      std::vector<amrex::BoxArray> const& covered, int axis,
                      int index, std::string const& path,
                      OutputMask const& mask, PlanePlan& plan, int first_step) {
  BL_PROFILE("LBM.WriteNativePlane");
  auto const& fine = levels.back()->DomainGeometry();
  int offset = index - fine.Domain().smallEnd(axis);
  std::vector<PlaneCell> cells;
  if (!plan.layout.faces.total) {
    for (int level = 0; level < int(levels.size()); ++level) {
      auto const& solver = *levels[level];
      auto const& geom = solver.DomainGeometry();
      auto const& state = solver.DistributionState();

      int plane = geom.Domain().smallEnd(axis) +
                  (offset >> (levels.size() - 1 - level));
      for (amrex::MFIter mfi(state, false); mfi.isValid(); ++mfi) {
        auto slice = mfi.validbox();
        if (plane < slice.smallEnd(axis) || plane > slice.bigEnd(axis))
          continue;
        slice.setRange(axis, plane);
        amrex::BoxList visible;
        if (level < int(covered.size()))
          covered[level].complementIn(visible, slice);
        else
          visible.push_back(slice);
        for (auto const& box : visible)
          plan.tiles.push_back(
              {level, mfi.index(), box,
               mask.Slice(level, mfi.index(), mfi.validbox(), box)});
      }
    }
  }
  // Recreate the AA reader each frame, retaining only static ownership and
  // masks.
  for (auto const& tile : plan.tiles) {
    auto const& [level, block, box, masks] = tile;
    auto const& solver = *levels[level];
    auto const& state = solver.DistributionState();
    auto reader = solver.MakePhysicalPopulationReader();
    int local = state.localindex(block);
    auto field = state.const_arrays()[local];
    amrex::Gpu::DeviceVector<Moments> device(box.numPts());
    auto values = device.data();

    amrex::Gpu::DeviceVector<CellMask> device_masks(masks.size());
    if (!masks.empty())
      amrex::Gpu::copy(amrex::Gpu::hostToDevice, masks.begin(), masks.end(),
                       device_masks.begin());
    CellMask const* flags = masks.empty() ? nullptr : device_masks.data();
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      auto q = box.index(amrex::IntVect(i, j, k));
      if (flags && flags[q].kind == 1) {
        values[q] = Moments{};
        return;
      }
      values[q] = reader.ReadMoments(field, local, i, j, k);
    });
    std::vector<Moments> host(box.numPts());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, device.begin(), device.end(),
                     host.begin());
    for (amrex::Long q = 0; q < box.numPts(); ++q) {
      auto iv = box.atOffset(q);
      auto const& m = host[q];
      PlaneCell p{m.rho, {m.ux, m.uy, m.uz}, level};
      p.iv = {iv[0], iv[1], iv[2]};
      p.block = block;
      if (!masks.empty()) {
        if (masks[q].kind == 1)
          continue;
        p.kind = masks[q].kind;
        p.fraction = masks[q].fraction;
      }
      cells.push_back(p);
    }
  }
  WritePlaneXdmf(path, levels, covered, axis, index, cells, plan.layout,
                 first_step);
}
} // namespace lbm3d
