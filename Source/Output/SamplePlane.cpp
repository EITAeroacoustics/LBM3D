#include "OutputMask.H"
#include <AMReX_BLProfiler.H>
#include "SamplePlane.H"
#include <LBM3D.H>
#include <algorithm>
#include <PhysicalPopulations.H>
#include <AMReX_BoxList.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>

namespace lbm3d {
void WriteNativePlane(std::vector<LBM3D const*> const& levels,
                      std::vector<amrex::BoxArray> const& covered, int axis,
                      int index, std::string const& path,
                      OutputMask const& mask, PlanePlan& plan,
                      PlaneWorkspace& work, int first_step) {
  BL_PROFILE("LBM.WriteNativePlane");
  auto const& fine = levels.back()->DomainGeometry();
  int offset = index - fine.Domain().smallEnd(axis);
  work.levels.reserve(levels.size());
  for (auto const* level : levels) {
    auto const& state = level->DistributionState();
    work.levels.push_back(
        {level->DomainGeometry(), state.boxArray(), state.DistributionMap()});
  }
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
    std::size_t capacity = work.device.size(), masked = work.masks.size();
    std::size_t samples = 0;
    for (auto const& tile : plan.tiles) {
      auto n = std::size_t(tile.box.numPts());
      samples += n;
      capacity = std::max(capacity, n);
      masked = std::max(masked, tile.masks.size());
      plan.visible += n - std::count_if(tile.masks.begin(), tile.masks.end(),
                                        [](CellMask const& flag) {
                                          return flag.kind == 1;
                                        });
    }
    // At most 64K samples per batch unless a single tile is larger.
    constexpr std::size_t batch_limit = 64 * 1024;
    work.host.resize(
        std::max({work.host.size(), capacity, std::min(samples, batch_limit)}));
    work.device.resize(capacity);
    work.masks.resize(masked);
  }
  auto& cells = work.cells;
  cells.clear();
  cells.reserve(plan.visible);
  // Keep the AA reader frame-local. The stream consumes each device
  // tile before reuse, while host destinations are disjoint until the wait.
  for (std::size_t first = 0; first < plan.tiles.size();) {
    std::size_t end = first, offset = 0;
    while (end < plan.tiles.size()) {
      auto const& tile = plan.tiles[end];
      if (tile.box.numPts() > work.host.size() - offset)
        break;
      auto const& [level, block, box, masks] = tile;
      auto const& solver = *levels[level];
      auto const& state = solver.DistributionState();
      auto reader = solver.MakePhysicalPopulationReader();
      int local = state.localindex(block);
      auto field = state.const_arrays()[local];
      auto values = work.device.data();
      if (!masks.empty())
        amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, masks.begin(),
                              masks.end(), work.masks.begin());
      CellMask const* flags = masks.empty() ? nullptr : work.masks.data();
      amrex::ParallelFor(
          box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            auto q = box.index(amrex::IntVect(i, j, k));
            if (flags && flags[q].kind == 1) {
              values[q] = Moments{};
              return;
            }
            values[q] = reader.ReadMoments(field, local, i, j, k);
          });
      amrex::Gpu::copyAsync(amrex::Gpu::deviceToHost, work.device.begin(),
                            work.device.begin() + box.numPts(),
                            work.host.begin() + offset);
      offset += box.numPts();
      ++end;
    }
    AMREX_ALWAYS_ASSERT(end > first);
    amrex::Gpu::streamSynchronize();
    offset = 0;
    for (; first < end; ++first) {
      auto const& [level, block, box, masks] = plan.tiles[first];
      for (amrex::Long q = 0; q < box.numPts(); ++q) {
        auto iv = box.atOffset(q);
        auto const& m = work.host[offset + q];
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
      offset += box.numPts();
    }
  }
  AMREX_ALWAYS_ASSERT(cells.size() == plan.visible);
  PlaneMeshView mesh{
      work.levels,           covered, axis, index, levels.front()->Time(),
      levels.front()->Step()};
  WritePlaneXdmf(path, mesh, cells, plan.layout, first_step, work.encoding);
  work.levels.clear();
}
} // namespace lbm3d
