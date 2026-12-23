#include "OutputMask.H"
#include <AMReX_BLProfiler.H>
#include "SamplePlane.H"
#include <LBM3D.H>
#include <algorithm>
#include <AMReX_BoxList.H>
#include <AMReX_MFIter.H>

namespace lbm3d {
void WriteNativePlane(std::vector<LBM3D const*> const& levels,
                      std::vector<amrex::BoxArray> const& covered, int axis,
                      int index, std::string const& path,
                      OutputMask const& mask, PlanePlan& plan,
                      PlaneWorkspace& work, FieldReadback& readback,
                      int first_step) {
  BL_PROFILE("LBM.WriteNativePlane");
  std::vector<PlaneLevelView> views;
  std::vector<PlaneCell> cells;
  if (!plan.layout.faces.total) {
    auto const& fine = levels.back()->DomainGeometry();
    int offset = index - fine.Domain().smallEnd(axis);
    views.reserve(levels.size());
    for (int level = 0; level < int(levels.size()); ++level) {
      auto const& solver = *levels[level];
      auto const& geom = solver.DomainGeometry();
      auto const& state = solver.DistributionState();
      views.push_back({geom, state.boxArray(), state.DistributionMap()});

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
        for (auto const& box : visible) {
          auto& tile = plan.tiles.emplace_back(
              PlanePlan::Tile{level, mfi.LocalIndex(), box, {}, {}});
          auto const& entries = mask.Entries(level, mfi.index());
          if (!entries.empty()) {
            tile.kinds.resize(box.numPts());
            tile.fractions.resize(box.numPts());
            OutputMask::FillSlice(entries, mfi.validbox(), box, tile.kinds,
                                  tile.fractions);
          }
        }
      }
    }
    std::size_t capacity = 0;
    std::size_t samples = 0;
    for (auto const& tile : plan.tiles) {
      auto n = std::size_t(tile.box.numPts());
      samples += n;
      capacity = std::max(capacity, n);
      plan.visible += n - std::count(tile.kinds.begin(), tile.kinds.end(), 1);
    }
    // Static rows follow the same visible tile order as the dynamic moments.
    // Only tiles containing solid slots need a mask on subsequent gathers.
    cells.reserve(plan.visible);
    std::size_t masked = 0;
    for (auto& [level, local, box, kinds, fractions] : plan.tiles) {
      int const block = levels[level]->DistributionState().IndexArray()[local];
      auto const begin = cells.size();
      for (amrex::Long q = 0; q < box.numPts(); ++q) {
        if (!kinds.empty() && kinds[q] == 1)
          continue;
        auto iv = box.atOffset(q);
        auto& cell =
            cells.emplace_back(PlaneCell{level, {iv[0], iv[1], iv[2]}, block});
        if (!kinds.empty()) {
          cell.kind = kinds[q];
          cell.fraction = fractions[q];
        }
      }
      std::vector<double>().swap(fractions);
      if (cells.size() - begin == std::size_t(box.numPts()))
        std::vector<std::uint8_t>().swap(kinds);
      masked = std::max(masked, kinds.size());
    }
    // At most 64K samples per batch unless a single tile is larger.
    constexpr std::size_t batch_limit = 64 * 1024;
    work.batch_size =
        std::max({work.batch_size, capacity, std::min(samples, batch_limit)});
    readback.Prepare(capacity, work.batch_size, masked);
  }
  auto& moments = work.moments;
  moments.clear();
  moments.reserve(plan.visible);
  // Keep the AA reader frame-local. The stream consumes each device
  // tile before reuse, while host destinations are disjoint until the wait.
  for (std::size_t first = 0; first < plan.tiles.size();) {
    std::size_t end = first, offset = 0;
    while (end < plan.tiles.size()) {
      auto const& tile = plan.tiles[end];
      if (tile.box.numPts() > work.batch_size - offset)
        break;
      auto const& solver = *levels[tile.level];
      auto const* kinds = readback.UploadAsync(tile.kinds);
      readback.GatherAsync(solver.DistributionState(),
                           solver.MakePhysicalPopulationReader(), tile.local,
                           tile.box, kinds, offset);
      offset += tile.box.numPts();
      ++end;
    }
    AMREX_ALWAYS_ASSERT(end > first);
    amrex::Gpu::streamSynchronize();
    offset = 0;
    for (; first < end; ++first) {
      auto const& tile = plan.tiles[first];
      auto const count = tile.box.numPts();
      auto const* samples = readback.host.data() + offset;
      if (tile.kinds.empty())
        moments.insert(moments.end(), samples, samples + count);
      else
        for (amrex::Long q = 0; q < count; ++q)
          if (tile.kinds[q] != 1)
            moments.push_back(samples[q]);
      offset += count;
    }
  }
  AMREX_ALWAYS_ASSERT(moments.size() == plan.visible);
  PlaneMeshView mesh{views,
                     covered,
                     cells,
                     axis,
                     index,
                     levels.front()->Time(),
                     levels.front()->Step()};
  WritePlaneXdmf(path, mesh, moments, plan.layout, first_step,
                 readback.encoding);
}
} // namespace lbm3d
