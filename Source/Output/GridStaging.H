#ifndef LBM3D_GRID_STAGING_H_
#define LBM3D_GRID_STAGING_H_

#include "VolumeTiles.H"
#include <FixedLevelClock.H>
#include <AMReX_BoxIterator.H>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace lbm3d::detail {
inline std::size_t StagingBytes(std::span<VolumeLevel const> levels, int rank,
                                bool all_blocks) {
  if (levels.empty() || levels.size() > detail::max_clock_levels)
    throw std::runtime_error("Invalid volume level count");
  std::size_t bytes = 0;
  int blocks = 0;
  VolumeLevel const* parent = nullptr;
  for (auto const& grid : levels) {
    if (all_blocks && !FitsPlotfileExtrema(grid.boxes.size()))
      throw std::overflow_error("Too many boxes for Plotfile min/max offsets");
    auto const& g = grid.geometry;
    if (grid.boxes.empty() || !grid.boxes.ixType().cellCentered() ||
        grid.boxes.size() != grid.mapping.size() || !g.Domain().ok() ||
        !g.Domain().cellCentered() || grid.step < 0 ||
        !std::isfinite(grid.time))
      throw std::runtime_error("Invalid volume grid or clock");
    if (parent) {
      auto const& p = parent->geometry;
      if (grid.step != detail::LevelStep(parent->step, 1) ||
          grid.time != parent->time ||
          g.Domain() != amrex::refine(p.Domain(), 2) || g.Coord() != p.Coord())
        throw std::runtime_error("Inconsistent volume refinement or time");
      for (int d = 0; d < 3; ++d)
        if (g.ProbLo(d) != p.ProbLo(d) || g.ProbHi(d) != p.ProbHi(d) ||
            2 * g.CellSize(d) != p.CellSize(d))
          throw std::runtime_error("Inconsistent volume physical bounds");
    }
    for (int id : grid.ids) {
      if (id < 0 || id >= grid.boxes.size())
        throw std::runtime_error("Invalid volume block index");
      if (grid.mapping[id] == rank) {
        auto const box = grid.boxes[id];
        if (!box.ok() || !g.Domain().contains(box))
          throw std::runtime_error("Invalid volume block bounds");
        if (!all_blocks && blocks == std::numeric_limits<int>::max())
          throw std::overflow_error("Too many CGNS zones");
        if (!all_blocks)
          ++blocks;
        auto const add = VolumePayload(box);
        bytes =
            all_blocks ? ArrayCapacity::Sum(bytes, add) : std::max(bytes, add);
      }
    }
    parent = &grid;
  }
  return bytes;
}

// Both output libraries consume contiguous, component-major CPU fields.
// The sink lends a ghost-free FAB or a single reusable zone buffer. Finish
// each owned block before requesting the next. No rank-wide validity map.
template <class Begin, class End>
void PackVolume(std::span<VolumeLevel const> levels,
                VolumeSamples const& sample, int rank, Begin begin, End end) {
  std::size_t lev = 0, next = 0;
  // Tiles arrive in IndexArray order. Skip team peers, including on levels
  // with no owned boxes. A premature end must not publish a partial shard.
  auto advance = [&]() -> int {
    for (; lev < levels.size(); ++lev, next = 0) {
      auto const& grid = levels[lev];
      while (next < grid.ids.size()) {
        auto const id = grid.ids[next++];
        if (grid.mapping[id] == rank)
          return id;
      }
    }
    return -1;
  };
  int expected = advance();
  double* scratch = nullptr;
  std::size_t filled = 0;
  sample([&](VolumeTile const& tile) {
    if (expected < 0 || tile.level != int(lev) || tile.block != expected)
      throw std::runtime_error("Unexpected volume block order");
    auto const& grid = levels[lev];
    auto const box = grid.boxes[expected];
    if (!tile.box.ok() || !box.contains(tile.box))
      throw std::runtime_error("Invalid volume tile extent");
    if (!tile.ValidSize())
      throw std::runtime_error("Invalid volume tile data");
    auto const cells = std::size_t(box.numPts());
    // fluid_valid is always 0 or 1. Mark unwritten cells without a bitmap.
    if (!filled) {
      scratch = begin(tile.level, expected);
      std::fill_n(scratch + 6 * cells, cells, -1.);
    }
    double* valid = scratch + 6 * cells;
    std::size_t q = 0;
    for (amrex::BoxIterator it(tile.box); it.ok(); ++it) {
      auto const offset = box.index(it());
      if (valid[offset] != -1.)
        throw std::runtime_error("Duplicate volume cell");
      auto const values = tile.Values(q++);
      for (std::size_t c = 0; c < values.size(); ++c)
        scratch[c * cells + offset] = values[c];
    }
    filled += q;
    if (filled != cells)
      return;

    end(cells);
    filled = 0;
    expected = advance();
  });
  if (expected != -1)
    throw std::runtime_error("Incomplete volume samples");
}
} // namespace lbm3d::detail
#endif
