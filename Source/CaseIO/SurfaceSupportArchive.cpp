#include "SurfaceSupportArchive.H"
#include "BlockArchive.H"
#include "OwnedRecordIndex.H"
#include "RecordView.H"
#include <bit>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace lbm3d::case_io {
namespace {
constexpr char name[] = "/SurfaceSupportV2";
constexpr int side = 2 * surface_ghost_cells + 1;
constexpr int max_support = side * side * side;

using Word = std::uint64_t;

void Check(bool valid) {
  if (!valid)
    throw std::runtime_error(
        "Invalid or mismatched native surface support archive");
}

// Bind the ordered rows to their geometry, not to a rank or local FAB index.
// Change the format tag when changing visibility, fitting or ghost semantics.
Word Identity(int level, amrex::Geometry const& geom, amrex::Box const& box,
              SurfelBoxData const& block) {
  Word hash = Digest("NativeSurface2", 14);
  auto add = [&](auto const& value) {
    hash = Digest(reinterpret_cast<char const*>(&value), sizeof(value), hash);
  };
  add(level);
  add(surface_ghost_cells);
  add(block.box_id);
  for (int d = 0; d < 3; ++d) {
    add(box.smallEnd(d));
    add(box.bigEnd(d));
    add(geom.Domain().smallEnd(d));
    add(geom.ProbLo(d));
    add(geom.CellSize(d));
  }
  for (auto const& face : block.facets) {
    add(face.subcell_id);
    add(face.surfel_cell);
    add(face.normal);
    add(Word(face.vertices.size()));
    for (auto const& v : face.vertices)
      add(v);
  }
  return hash;
}

// Bit zero selects radius 3 instead of 2. Remaining bits follow BoxIterator
// order (x fastest), so removing zero bits never permutes the FP64 weights.
constexpr int inner = surface_ghost_cells - 1;
constexpr std::size_t MaskBytes(int radius) {
  int width = 2 * radius + 1;
  return (1 + width * width * width + 7) / 8;
}

template <class Offset>
std::string Encode(Word identity, SurfaceStencil const& table,
                   std::vector<Offset> const& offsets,
                   SurfelBoxData const& block, amrex::Box const& box) {
  Check(offsets.size() == table.weights.size() &&
        table.starts.back() == table.weights.size());
  Check(SurfacePatchCells(box) > 0);
  auto shell = amrex::grow(box, surface_ghost_cells);
  std::string data;
  data.reserve(2 * sizeof(Word) +
               block.facets.size() * MaskBytes(surface_ghost_cells) +
               table.weights.size() * sizeof(double));
  Word rows = block.facets.size();
  data.append(reinterpret_cast<char const*>(&identity), sizeof(identity));
  data.append(reinterpret_cast<char const*>(&rows), sizeof(rows));
  // Decode each shell offset once, before the row radius is known.
  std::array<amrex::IntVect, max_support> cells;
  for (std::size_t i = 0; i < rows; ++i) {
    auto first = table.starts[i], last = table.starts[i + 1];
    Check(last >= first + 4 && last - first <= max_support &&
          last <= offsets.size());
    amrex::IntVect center(block.facets[i].surfel_cell);
    amrex::Box cube = amrex::grow(amrex::Box(center, center), inner);
    bool wide = false;
    for (auto j = first; j < last; ++j) {
      int offset = offsets[j];
      Check(offset >= 0 && offset < shell.numPts() &&
            (j == first || offset > offsets[j - 1]));
      auto& cell = cells[j - first];
      cell = shell.atOffset(offset);
      wide |= !cube.contains(cell);
    }
    if (wide)
      cube.grow(1);
    unsigned char mask[MaskBytes(surface_ghost_cells)]{};
    mask[0] = wide;
    for (auto j = first; j < last; ++j) {
      auto const& iv = cells[j - first];
      Check(cube.contains(iv));
      int bit = 1 + cube.index(iv);
      mask[bit / 8] |= 1u << (bit % 8);
    }
    data.append(reinterpret_cast<char const*>(mask), MaskBytes(inner + wide));
  }
  if (!table.weights.empty())
    data.append(reinterpret_cast<char const*>(table.weights.data()),
                table.weights.size() * sizeof(double));
  return data;
}

template <class Offset>
SurfaceStencil Decode(std::string_view data, Word identity,
                      SurfelBoxData const& block, amrex::Box const& box) {
  auto take = [&](auto& value) {
    Check(sizeof(value) <= data.size());
    std::memcpy(&value, data.data(), sizeof(value));
    data.remove_prefix(sizeof(value));
  };
  Word key, rows;
  take(key);
  take(rows);
  Check(key == identity && rows == block.facets.size());
  SurfaceStencil table;
  auto& offsets = table.offsets.emplace<std::vector<Offset>>();
  table.starts.reserve(rows + 1);
  auto shell = amrex::grow(box, surface_ghost_cells);
  Check(data.size() >= rows * MaskBytes(inner));
  offsets.reserve((data.size() - rows * MaskBytes(inner)) / sizeof(double));
  for (auto const& face : block.facets) {
    Check(!data.empty());
    int radius = inner + (data.front() & 1);
    auto bytes = MaskBytes(radius);
    Check(data.size() >= bytes);
    amrex::IntVect center(face.surfel_cell);
    auto cube = amrex::grow(amrex::Box(center, center), radius);
    Check(shell.contains(cube));
    for (std::size_t b = 0; b < bytes; ++b) {
      unsigned bits = static_cast<unsigned char>(data[b]);
      if (!b)
        bits &= ~1u;
      while (bits) {
        int pos = int(8 * b) + std::countr_zero(bits) - 1;
        Check(pos < cube.numPts());
        offsets.push_back(shell.index(cube.atOffset(pos)));
        bits &= bits - 1;
      }
    }
    data.remove_prefix(bytes);
    Check(offsets.size() >= table.starts.back() + 4);
    table.starts.push_back(offsets.size());
  }
  Check(data.size() == offsets.size() * sizeof(double));
  table.weights.resize(offsets.size());
  if (!data.empty())
    std::memcpy(table.weights.data(), data.data(), data.size());
  for (double weight : table.weights)
    Check(std::isfinite(weight));
  return table;
}
} // namespace

void WriteSurfaceSupport(std::string const& directory, int level,
                         amrex::Geometry const& geom,
                         amrex::LayoutData<SurfelBoxData> const& facets,
                         std::vector<SurfaceStencil> const& tables) {
  auto const& boxes = facets.boxArray();
  auto const local = LocalRecords(facets);
  Check(local.size() == tables.size());
  auto const slots = OwnedRecordIndex(boxes, facets.DistributionMap(), facets,
                                      InvalidRecord::Throw);
  WriteArchive(directory + name, slots.layout, [&](int id) {
    auto const i = slots[id];
    auto const& block = local[i];
    auto const& table = tables.at(i);
    Check(table.starts.size() == block.facets.size() + 1);
    auto key = Identity(level, geom, boxes[id], block);
    return std::visit(
        [&](auto const& offsets) {
          return Encode(key, table, offsets, block, boxes[id]);
        },
        table.offsets);
  });
}

std::vector<SurfaceStencil>
ReadSurfaceSupport(std::string const& directory, int level,
                   amrex::Geometry const& geom, amrex::BoxArray const& boxes,
                   RecordLayout const& layout,
                   std::vector<SurfelBoxData> const& facets) {
  std::vector<SurfaceStencil> tables(facets.size());
  auto path = directory + name;
  ReadRecordViews(path, layout, [&](int id, std::string_view data) {
    auto it =
        std::lower_bound(facets.begin(), facets.end(), id,
                         [](auto const& b, int i) { return b.box_id < i; });
    Check(it != facets.end() && it->box_id == id);
    auto key = Identity(level, geom, boxes[id], *it);
    auto box = boxes[id];
    int const cells = SurfacePatchCells(box);
    Check(cells > 0);
    auto& table = tables[it - facets.begin()];
    if (NarrowSurfaceOffsets(cells))
      table = Decode<std::uint16_t>(data, key, *it, box);
    else
      table = Decode<int>(data, key, *it, box);
  });
  return tables;
}
} // namespace lbm3d::case_io
