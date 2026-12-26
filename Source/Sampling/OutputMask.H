#ifndef LBM3D_OUTPUT_MASK_H_
#define LBM3D_OUTPUT_MASK_H_

#include <SurfelData.H>
#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>
#include <AMReX_Geometry.H>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace lbm3d {
// Local fixed-grid geometry. Keep only non-regular offsets and fractions,
// never centroids, vertex arrays or a dense domain mask.
class OutputMask {
public:
  struct Entry {
    amrex::Long offset;
    double fraction;
  };

  bool Enabled() const { return m_enabled; }

  // A rank may have no cut cells but must still enter probe validation.
  void AddLevel(int level, amrex::Geometry const& geometry,
                amrex::BoxArray const& boxes,
                std::span<SurfelBoxData const> local) {
    auto const error = TryAddLevel(level, geometry, boxes, local);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(error.empty(), error);
  }

  // Collective callers can agree on the local error before exchanging data.
  // Discard the partially built mask on failure.
  std::string TryAddLevel(int level, amrex::Geometry const& geometry,
                          amrex::BoxArray const& boxes,
                          std::span<SurfelBoxData const> local) {
    m_enabled = true;
    return BuildLevel(
        level, geometry, boxes, local,
        [&](int id) -> auto& { return m_blocks[{level, id}]; },
        [](int, std::span<Entry const>) {});
  }

  // One record per LayoutData slot. Visit every nonempty block in slot order.
  // Entries are sorted by AMReX offset and valid only during the callback.
  template <class Visit>
  static std::string
  VisitLocalBlocks(int level, amrex::Geometry const& geometry,
                   amrex::BoxArray const& boxes,
                   std::span<SurfelBoxData const> local, Visit visit) {
    std::vector<Entry> scratch;
    auto storage = [&](int) -> auto& {
      scratch.clear();
      return scratch;
    };
    return BuildLevel(level, geometry, boxes, local, storage, visit);
  }

private:
  template <class Storage, class Visit>
  static std::string BuildLevel(int level, amrex::Geometry const& geometry,
                                amrex::BoxArray const& boxes,
                                std::span<SurfelBoxData const> local,
                                Storage storage, Visit visit) {
    auto const dx = geometry.CellSizeArray();
    double const volume = dx[0] * dx[1] * dx[2];
    if (!(volume > 0 && std::isfinite(volume)))
      return "Invalid EB2 cell volume at level " + std::to_string(level);
    for (auto const& block : local) {
      int const id = block.box_id;
      if (id < 0 || id >= boxes.size())
        return "Invalid EB2 output box " + std::to_string(id);
      if (block.fluid_cells.empty())
        continue;
      auto& entries = storage(id);
      auto const error =
          AddBlock(entries, boxes[id], volume, block.fluid_cells);
      if (error)
        return std::string(error) + " level=" + std::to_string(level) +
               " box=" + std::to_string(id);
      visit(id, std::span<Entry const>(entries));
    }
    return {};
  }

  static char const* AddBlock(std::vector<Entry>& entries,
                              amrex::Box const& valid, double volume,
                              std::vector<SurfelFluidCellData> const& cells) {
    entries.reserve(cells.size());
    for (auto const& fluid : cells) {
      amrex::IntVect iv(fluid.cell);
      if (!valid.contains(iv) || !std::isfinite(fluid.volume) ||
          fluid.volume < 0 || fluid.volume > volume * (1. + 1.e-12))
        return "Invalid EB2 output volume or cell.";
      entries.push_back({valid.index(iv), std::min(1., fluid.volume / volume)});
    }
    std::sort(entries.begin(), entries.end(),
              [](auto const& a, auto const& b) { return a.offset < b.offset; });
    auto const duplicate = std::adjacent_find(
        entries.begin(), entries.end(),
        [](auto const& a, auto const& b) { return a.offset == b.offset; });
    return duplicate == entries.end() ? nullptr : "Duplicate EB2 output cell.";
  }

public:
  std::vector<Entry> const& Entries(int level, int id) const {
    static std::vector<Entry> const empty;
    auto it = m_blocks.find({level, id});
    return it == m_blocks.end() ? empty : it->second;
  }
  Entry const* Find(int level, int id, amrex::Long offset) const {
    auto const& entries = Entries(level, id);
    auto it = std::lower_bound(
        entries.begin(), entries.end(), offset,
        [](auto const& a, auto index) { return a.offset < index; });
    return it != entries.end() && it->offset == offset ? &*it : nullptr;
  }

  // Write in AMReX box order directly into the caller's host storage.
  // An empty fraction span requests only the solid exclusion mask. In this
  // mode all positive volumes are valid, including partially filled cells.
  // AddBlock guarantees unique offsets. Count each excluded slot once.
  static std::size_t FillSlice(std::span<Entry const> entries,
                               amrex::Box const& valid,
                               amrex::Box const& region,
                               std::span<std::uint8_t> kinds,
                               std::span<double> fractions) {
    AMREX_ALWAYS_ASSERT(
        kinds.size() == std::size_t(region.numPts()) &&
        (fractions.empty() || fractions.size() == kinds.size()));
    std::fill(kinds.begin(), kinds.end(), 3);
    std::fill(fractions.begin(), fractions.end(), 1.);
    // Linear offsets are monotone along each axis. The corner interval
    // bounds the candidate set, but may contain gaps between rows.
    bool const whole = region == valid;
    if (entries.size() > 32 && !whole && region.ok() &&
        valid.contains(region)) {
      auto lo = valid.index(region.smallEnd()),
           hi = valid.index(region.bigEnd());
      auto first = std::lower_bound(
          entries.begin(), entries.end(), lo,
          [](auto const& entry, auto offset) { return entry.offset < offset; });
      auto last = std::upper_bound(
          first, entries.end(), hi,
          [](auto offset, auto const& entry) { return offset < entry.offset; });
      entries = std::span<Entry const>(first, last);
    }
    std::size_t solid = 0;
    for (auto const& cell : entries) {
      if (fractions.empty() && cell.fraction > 0.)
        continue;
      // AddBlock already validated and indexed complete FABs in AMReX order.
      auto q = cell.offset;
      if (!whole) {
        auto const iv = valid.atOffset(q);
        if (!region.contains(iv))
          continue;
        q = region.index(iv);
      }
      if (!fractions.empty())
        fractions[q] = cell.fraction;
      kinds[q] = cell.fraction > 0. ? 2 : 1;
      solid += kinds[q] == 1;
    }
    return solid;
  }

private:
  bool m_enabled = false;
  std::map<std::pair<int, int>, std::vector<Entry>> m_blocks;
};
} // namespace lbm3d
#endif
