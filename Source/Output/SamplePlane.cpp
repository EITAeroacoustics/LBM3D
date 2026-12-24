#include "OutputMask.H"
#include <AMReX_BLProfiler.H>
#include "SamplePlane.H"
#include <LBM3D.H>
#include <algorithm>
#include <array>
#include <limits>
#include <GridQuery.H>
#include <AMReX_BoxList.H>
#include <AMReX_Loop.H>
#include <AMReX_MFIter.H>

namespace lbm3d {
void WriteNativePlane(std::vector<LBM3D const*> const& levels,
                      std::vector<amrex::BoxArray> const& covered, int axis,
                      int index, std::string const& path,
                      OutputMask const& mask, PlanePlan& plan,
                      FieldReadback& readback, int first_step) {
  BL_PROFILE("LBM.WriteNativePlane");
  std::vector<PlaneLevelView> views;
  std::vector<PlaneCell> cells;
  if (!plan.layout.faces.total) {
    auto const& fine = levels.back()->DomainGeometry();
    int offset = index - fine.Domain().smallEnd(axis);
    std::size_t capacity = 0, samples = 0, visible_cells = 0;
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
          auto const n = std::size_t(box.numPts());
          auto& tile = plan.tiles.emplace_back(
              PlanePlan::Tile{level, mfi.LocalIndex(), box, {}, {}});
          auto const& entries = mask.Entries(level, mfi.index());
          if (!entries.empty()) {
            tile.kinds.resize(n);
            tile.fractions.resize(n);
            OutputMask::FillSlice(entries, mfi.validbox(), box, tile.kinds,
                                  tile.fractions);
          }
          auto const solid =
              std::size_t(std::count(tile.kinds.begin(), tile.kinds.end(), 1));
          if (solid == n) {
            plan.tiles.pop_back();
            continue;
          }
          visible_cells += n - solid;
        }
      }
    }
    // Static rows follow the same visible tile order as the dynamic moments.
    // Only tiles containing solid slots need a mask on subsequent gathers.
    cells.reserve(visible_cells);
    int const u = (axis + 1) % 3, v = (axis + 2) % 3;
    grid::Hits hits;
    std::array<std::vector<unsigned char>, 4> splits;
    std::size_t masked = 0;
    for (auto& tile : plan.tiles) {
      auto& [level, local, box, kinds, fractions] = tile;
      int const block = levels[level]->DistributionState().IndexArray()[local];
      // Visible tiles have no finer coverage inside. Query only the four
      // exterior strips, keeping opposite edges separate on one-cell tiles.
      bool has_splits = false;
      if (level < int(covered.size())) {
        for (int edge = 0; edge < 4; ++edge) {
          int const d = edge % 2 ? u : v, along = edge % 2 ? v : u;
          bool const high = edge == 1 || edge == 2;
          auto const strip =
              high ? amrex::adjCellHi(box, d) : amrex::adjCellLo(box, d);
          grid::Intersections(covered[level], strip, hits);
          auto& marks = splits[edge];
          marks.clear();
          if (hits.empty())
            continue;
          has_splits = true;
          marks.resize(box.length(along));
          for (auto const& [id, part] : hits)
            std::fill_n(marks.begin() +
                            (part.smallEnd(along) - box.smallEnd(along)),
                        part.length(along), 1u << edge);
        }
      }
      auto const begin = cells.size();
      // A byte offset replaces a byte mask without another allocation.
      // Larger mixed tiles retain their original dense mask.
      bool const byte_offsets =
          kinds.size() <= 1u + std::numeric_limits<std::uint8_t>::max();
      std::size_t offset = 0;
      amrex::LoopOnCpu(box, [&](amrex::IntVect const& iv) {
        auto const q = offset++;
        if (!kinds.empty() && kinds[q] == 1)
          return;
        auto& cell =
            cells.emplace_back(PlaneCell{level, {iv[0], iv[1], iv[2]}, block});
        // At the low corner, all four incident cells lie in this local
        // visible tile if both lower neighbours are inside it.
        cell.interior_low_corner =
            iv[u] > box.smallEnd(u) && iv[v] > box.smallEnd(v);
        if (has_splits) {
          for (int edge = 0; edge < 4; ++edge) {
            int const d = edge % 2 ? u : v, along = edge % 2 ? v : u;
            bool const high = edge == 1 || edge == 2;
            if (!splits[edge].empty() &&
                iv[d] == (high ? box.bigEnd(d) : box.smallEnd(d)))
              cell.split_edges |= splits[edge][iv[along] - box.smallEnd(along)];
          }
        }
        if (!kinds.empty()) {
          cell.kind = kinds[q];
          cell.fraction = fractions[q];
          if (byte_offsets)
            kinds[cells.size() - begin - 1] = static_cast<std::uint8_t>(q);
        }
      });
      std::vector<double>().swap(fractions);
      if (cells.size() - begin == std::size_t(box.numPts()))
        std::vector<std::uint8_t>().swap(kinds);
      else if (byte_offsets)
        kinds.resize(cells.size() - begin);
      masked = std::max(masked, kinds.size());
      samples += tile.ReadCount();
      capacity = std::max(capacity, tile.ReadCount());
    }
    // At most 64K samples per batch unless a single tile is larger.
    constexpr std::size_t batch_limit = 64 * 1024;
    plan.batch_size = std::max(capacity, std::min(samples, batch_limit));
    readback.Prepare(capacity, plan.batch_size, masked);
  }
  std::size_t first = 0;
  auto next = [&]() -> std::span<Moments const> {
    while (first < plan.tiles.size()) {
      std::size_t end = first, offset = 0;
      while (end < plan.tiles.size()) {
        auto const& tile = plan.tiles[end];
        auto const count = tile.ReadCount();
        if (count > plan.batch_size - offset)
          break;
        auto const& solver = *levels[tile.level];
        auto const* kinds = readback.UploadAsync(tile.kinds);
        readback.GatherAsync(solver.DistributionState(),
                             solver.MakePhysicalPopulationReader(), tile.local,
                             tile.box, kinds, offset, count);
        offset += count;
        ++end;
      }
      AMREX_ALWAYS_ASSERT(end > first);
      amrex::Gpu::streamSynchronize();
      // Only the dense masks can leave holes in the completed batch.
      auto* data = readback.host.data();
      std::size_t used = 0;
      offset = 0;
      for (; first < end; ++first) {
        auto const& tile = plan.tiles[first];
        auto const count = tile.ReadCount();
        bool const masked = tile.kinds.size() == std::size_t(tile.box.numPts());
        if (!masked && used == offset)
          used += count;
        else
          for (std::size_t q = 0; q < count; ++q)
            if (!masked || tile.kinds[q] != 1)
              data[used++] = data[offset + q];
        offset += count;
      }
      if (used)
        return {data, used};
    }
    return {};
  };
  PlaneMeshView mesh{views,
                     covered,
                     cells,
                     axis,
                     index,
                     levels.front()->Time(),
                     levels.front()->Step()};
  WritePlaneXdmf(path, mesh, next, plan.layout, first_step, readback.encoding);
}
} // namespace lbm3d
