#ifndef LBM3D_OUTPUT_MASK_H_
#define LBM3D_OUTPUT_MASK_H_

#include <SurfelData.H>
#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>
#include <AMReX_Geometry.H>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <utility>

namespace lbm3d {
struct CellMask {
  double fraction = 1.;
  std::uint8_t kind = 3;
};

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
                std::vector<SurfelBoxData> const& local) {
    auto const error = TryAddLevel(level, geometry, boxes, local);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(error.empty(), error);
  }

  // Collective callers can agree on the local error before exchanging data.
  // Discard the partially built mask on failure.
  std::string TryAddLevel(int level, amrex::Geometry const& geometry,
                          amrex::BoxArray const& boxes,
                          std::vector<SurfelBoxData> const& local) {
    m_enabled = true;
    auto const dx = geometry.CellSizeArray();
    double const volume = dx[0] * dx[1] * dx[2];
    if (!(volume > 0 && std::isfinite(volume)))
      return "Invalid EB2 cell volume at level " + std::to_string(level);
    for (auto const& block : local) {
      int const id = block.box_id;
      if (id < 0 || id >= boxes.size())
        return "Invalid EB2 output box " + std::to_string(id);
      auto const error =
          AddBlock(level, id, boxes[id], volume, block.fluid_cells);
      if (error)
        return std::string(error) + " level=" + std::to_string(level) +
               " box=" + std::to_string(id);
    }
    return {};
  }

private:
  char const* AddBlock(int level, int id, amrex::Box const& valid,
                       double volume,
                       std::vector<SurfelFluidCellData> const& cells) {
    if (cells.empty())
      return nullptr;
    auto& entries = m_blocks[{level, id}];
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
  bool Solid(int level, int id, amrex::Long offset) const {
    auto const& entries = Entries(level, id);
    auto it = std::lower_bound(
        entries.begin(), entries.end(), offset,
        [](auto const& a, auto index) { return a.offset < index; });
    return it != entries.end() && it->offset == offset && it->fraction == 0.;
  }

  std::vector<CellMask> Slice(int level, int id, amrex::Box const& valid,
                              amrex::Box const& region) const {
    auto const& entries = Entries(level, id);
    if (entries.empty())
      return {};
    std::vector<CellMask> result(region.numPts());
    FillSlice(entries, valid, region, result);
    return result;
  }

  // Caller supplies a regular-fluid initialized tile in box index order.
  static void FillSlice(std::span<Entry const> entries, amrex::Box const& valid,
                        amrex::Box const& region, std::span<CellMask> result) {
    AMREX_ALWAYS_ASSERT(result.size() == std::size_t(region.numPts()));
    for (auto const& cell : entries) {
      auto const iv = valid.atOffset(cell.offset);
      if (region.contains(iv))
        result[region.index(iv)] = {
            cell.fraction,
            static_cast<std::uint8_t>(cell.fraction > 0. ? 2 : 1)};
    }
  }

private:
  bool m_enabled = false;
  std::map<std::pair<int, int>, std::vector<Entry>> m_blocks;
};
} // namespace lbm3d
#endif
