#include "OutputMask.H"
#include <AMReX_BLProfiler.H>
#include "SamplePlane.H"
#include <LBM3D.H>
#include <algorithm>
#include <array>
#include <limits>
#include <GridQuery.H>
#include <AMReX_BoxList.H>
#include <AMReX_BoxIterator.H>
#include <CollectiveCallback.H>
#include <functional>

namespace lbm3d {
void WriteNativePlane(std::vector<LBM3D const*> const& levels,
                      std::vector<amrex::BoxArray> const& covered, int axis,
                      int index, std::string const& path,
                      OutputMask const& mask, PlanePlan& plan,
                      FieldReadback& readback, int first_step) {
  BL_PROFILE("LBM.WriteNativePlane");
  std::vector<PlaneLevelView> views;
  // Append only the actual visible rows. Segmented storage avoids an
  // upper-bound allocation for solid tiles and a second pass over EB data.
  PlaneRows rows;
  std::size_t capacity = 0, masked = 0, encoded = 0;
  auto build = [&](std::vector<std::uint16_t>& offsets) {
    auto& cells = rows.emplace();
    auto const& fine = levels.back()->DomainGeometry();
    int fine_offset = index - fine.Domain().smallEnd(axis);
    constexpr std::size_t batch_limit = 64 * 1024;
    std::size_t samples = 0, visible_cells = 0, cached = 0;
    std::vector<double> fractions;
    int const u = (axis + 1) % 3, v = (axis + 2) % 3;
    grid::Hits hits;
    std::array<std::vector<unsigned char>, 4> splits;
    auto find_hits = [&](int level, amrex::Box halo) {
      halo.grow(u, 1);
      halo.grow(v, 1);
      grid::Intersections(covered[level], halo, hits);
    };
    auto append = [&](int level, int local, int id, amrex::Box const& valid,
                      amrex::Box const& box) {
      auto const n = std::size_t(box.numPts());
      auto& tile =
          plan.tiles.emplace_back(PlanePlan::Tile{level, local, box, {}});
      auto const& entries = mask.Entries(level, id);
      std::size_t solid = 0;
      if (!entries.empty()) {
        tile.kinds.resize(n);
        fractions.clear();
        fractions.resize(n);
        solid =
            OutputMask::FillSlice(entries, valid, box, tile.kinds, fractions);
      }
      if (solid == n) {
        plan.tiles.pop_back();
        return;
      }
      visible_cells = ArrayCapacity::Sum(visible_cells, n - solid);
      // One batch of offsets at most per time series (128 KiB/rank).
      // Larger or excess tiles keep the bounded upload path.
      if (first_step >= 0 && solid &&
          n <= 1u + std::numeric_limits<std::uint16_t>::max() &&
          n - solid <= batch_limit - cached) {
        tile.first_visible = static_cast<std::uint32_t>(cached);
        tile.visible_count = static_cast<std::uint32_t>(n - solid);
        cached += n - solid;
        offsets.resize(cached);
      }

      auto& kinds = tile.kinds;
      auto const first_visible = tile.first_visible;
      auto const visible_count = tile.visible_count;
      // Clip the slice hits to each visible tile's edges. Keep opposite
      // edges separate even on a one-cell tile.
      bool has_splits = false;
      if (!hits.empty()) {
        for (int edge = 0; edge < 4; ++edge) {
          int const d = edge % 2 ? u : v, along = edge % 2 ? v : u;
          bool const high = edge == 1 || edge == 2;
          auto const strip =
              high ? amrex::adjCellHi(box, d) : amrex::adjCellLo(box, d);
          auto& marks = splits[edge];
          marks.clear();
          for (auto const& hit : hits) {
            auto const part = hit.second & strip;
            if (!part.ok())
              continue;
            has_splits = true;
            if (marks.empty())
              marks.resize(box.length(along));
            std::fill_n(marks.begin() +
                            (part.smallEnd(along) - box.smallEnd(along)),
                        part.length(along), 1u << edge);
          }
        }
      }
      auto const begin = cells.size();
      // A byte offset replaces a byte mask without another allocation.
      // Larger mixed tiles use the volume writer's packed exclusions.
      bool const byte_offsets = tile.FitsByteOffsets();
      std::size_t offset = 0;
      // Appending a row can allocate. Let failures escape to the common
      // preparation check without crossing a noexcept loop callback.
      for (amrex::BoxIterator it(box); it.ok(); ++it) {
        auto const& iv = it();
        auto const q = offset++;
        if (!kinds.empty() && kinds[q] == 1)
          continue;
        auto& cell =
            cells.emplace_back(PlaneCell{level, {iv[0], iv[1], iv[2]}, id});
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
          auto const row = cells.size() - begin - 1;
          if (visible_count)
            offsets[first_visible + row] = static_cast<std::uint16_t>(q);
          else if (byte_offsets)
            kinds[row] = static_cast<std::uint8_t>(q);
        }
      }
      if (visible_count || cells.size() - begin == std::size_t(box.numPts()))
        std::vector<std::uint8_t>().swap(kinds);
      else if (byte_offsets)
        kinds.resize(cells.size() - begin);
      else
        kinds = FieldReadback::PackExclusions(kinds);
      masked = std::max(masked, kinds.size());
      samples = ArrayCapacity::Sum(samples, tile.ReadCount());
      capacity = std::max(capacity, tile.ReadCount());
    };
    views.reserve(levels.size());
    for (int level = 0; level < int(levels.size()); ++level) {
      auto const& solver = *levels[level];
      auto const& geom = solver.DomainGeometry();
      auto const& state = solver.DistributionState();
      views.push_back({geom, state.boxArray(), state.DistributionMap()});

      // Slice the native index space once. Intersect only locally owned
      // boxes, in FAB order, without materializing a 3-D moment MultiFab.
      int const plane = geom.Domain().smallEnd(axis) +
                        (fine_offset >> (levels.size() - 1 - level));
      auto const slab = amrex::makeSlab(geom.Domain(), axis, plane);
      auto const& ids = state.IndexArray();
      for (int local = 0; local < ids.size(); ++local) {
        int const id = ids[local];
        auto const valid = state.boxArray()[id];
        auto const slice = valid & slab;
        if (!slice.ok())
          continue;
        // Every visible tile and its four edge strips fit this envelope.
        // Keep AMReX's native traversal order for partially covered slices.
        if (level < int(covered.size())) {
          find_hits(level, slice);
        } else {
          hits.clear();
        }
        // Aligned 2:1 coverage is disjoint, so clipped areas add exactly.
        amrex::Long hidden = 0;
        for (auto const& hit : hits) {
          auto const part = hit.second & slice;
          if (part.ok())
            hidden += part.numPts();
        }
        if (hidden == slice.numPts())
          continue;
        if (!hidden) {
          append(level, local, id, valid, slice);
          continue;
        }
        amrex::BoxList visible;
        covered[level].complementIn(visible, slice);
        // One rectangular cut can produce four fragments. Bound replay
        // of a slice's hits when multiple cuts fragment it more heavily.
        bool const fragmented = visible.data().size() > splits.size();
        for (auto const& box : visible) {
          if (fragmented)
            find_hits(level, box);
          append(level, local, id, valid, box);
        }
      }
    }
    AMREX_ALWAYS_ASSERT(visible_cells == cells.size());
    // At most 64K samples per batch unless a single tile is larger.
    plan.batch_size = std::max(capacity, std::min(samples, batch_limit));
    // The first moment write encodes density and three velocity components.
    // First-frame XYZ shares the encoder. At most eight corners per cell.
    encoded = std::max(
        std::clamp<std::size_t>(visible_cells, 1, batch_limit) * 4,
        3 * std::clamp<std::size_t>(ArrayCapacity::Bytes(visible_cells, 8), 1,
                                    mesh_array_capacity));
  };
  if (!plan.layout.faces.total) {
    std::vector<std::uint16_t> offsets;
    auto const step = levels.front()->Step();
    detail::CollectiveCallback(amrex::ParallelDescriptor::Communicator(),
                               "plane tiles", step, [&] { build(offsets); });
    auto const cached = offsets.size();
    auto upload = [&] {
      if (cached) {
        plan.visible.resize(cached, amrex::GrowthStrategy::Exact);
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, offsets.begin(),
                         offsets.end(), plan.visible.begin());
      }
    };
    readback.Prepare(
        capacity, plan.batch_size, masked, encoded,
        {CapacityBytes(offsets), 0,
         ArrayCapacity::VectorBytes(cached, sizeof(std::uint16_t))},
        step, upload);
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
        auto const& state = solver.DistributionState();
        auto const reader = solver.MakePhysicalPopulationReader();
        if (tile.HasBitmap())
          readback.GatherAsync<true>(state, reader, tile.local, tile.box, kinds,
                                     offset);
        else {
          auto const* visible = tile.visible_count
                                    ? plan.visible.data() + tile.first_visible
                                    : nullptr;
          readback.GatherAsync(state, reader, tile.local, tile.box, kinds,
                               offset, count, visible);
        }
        offset += count;
        ++end;
      }
      AMREX_ALWAYS_ASSERT(end > first);
      amrex::Gpu::streamSynchronize();
      // Only bitmap tiles can leave holes in the completed batch.
      auto* data = readback.host.data();
      std::size_t used = 0;
      offset = 0;
      for (; first < end; ++first) {
        auto const& tile = plan.tiles[first];
        auto const count = tile.ReadCount();
        bool const masked = tile.HasBitmap();
        if (!masked && used == offset)
          used += count;
        else
          for (std::size_t q = 0; q < count; ++q)
            if (!masked || !FieldReadback::Excluded(tile.kinds.data(), q))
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
                     rows,
                     axis,
                     index,
                     levels.front()->Time(),
                     levels.front()->Step()};
  WritePlaneXdmf(path, mesh, std::ref(next), plan.layout, first_step,
                 readback.encoding);
}
} // namespace lbm3d
