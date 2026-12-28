#include <optional>
#include <SampleStorage.H>
#include "FieldBuffer.H"
#include "ScientificOutput.H"
#include "FieldReadback.H"
#include "GridFrame.H"
#include "GridSeries.H"
#include "ScientificFile.H"
#include "OutputMask.H"
#include "VolumeStrips.H"

#include <CollectiveCallback.H>
#include <stdexcept>
#include <AMReX_BLProfiler.H>
#include <AMReX_BoxList.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_Loop.H>
#include <AMReX_Print.H>
#include <algorithm>
#include <functional>
#include <limits>
#include <type_traits>
#include <span>
#include <utility>
#include <variant>

namespace lbm3d {
namespace {
namespace mpi = amrex::ParallelDescriptor;
using amrex::Box;
using amrex::IntVect;

struct Tile {
  int block, local;
  Box box;
  std::vector<Box> covered;
};
// Visit one start per contiguous x row, in AMReX storage order.
template <class F> void ForEachRow(Box box, F const& visit) {
  box.setRange(0, box.smallEnd(0));
  amrex::LoopOnCpu(box, visit);
}

struct Selection {
  struct Run {
    int offset, length;
  };
  struct Row {
    IntVect start;
    Run run;
  };
  std::vector<Tile> tiles;
  std::vector<Run> runs;
  int count = 0;
  // HDF5 visits the union of disjoint hyperslabs in [k,j,i] order.
  // Retain contiguous source ranges, not a second copy of the samples.
  template <class Parts, class GetBox>
  void PlanRows(std::vector<Row>& rows, Parts const& parts, GetBox get_box) {
    // A tile's first and last cells bound its entire file order. When
    // these intervals are ordered, concatenation needs no row expansion.
    auto overlaps = [&](auto const& a, auto const& b) {
      return get_box(a).bigEnd() >= get_box(b).smallEnd();
    };
    if (std::adjacent_find(parts.begin(), parts.end(), overlaps) ==
        parts.end()) {
      // Empty runs denote identity order, including empty ranks.
      return;
    }
    std::size_t n = 0;
    for (auto const& part : parts) {
      auto const& box = get_box(part);
      n += box.numPts() / box.length(0);
    }
    rows.clear();
    rows.reserve(n);
    int base = 0;
    for (auto const& part : parts) {
      auto const& box = get_box(part);
      ForEachRow(box, [&](IntVect const& start) {
        rows.push_back({start, {base, box.length(0)}});
        base += box.length(0);
      });
    }
    std::sort(rows.begin(), rows.end(),
              [](Row const& a, Row const& b) { return a.start < b.start; });
    // Compact into the consumed prefix of the scratch array before
    // allocating the persistent list, which lives across all frames.
    std::size_t used = 0;
    for (auto const& row : rows) {
      auto const run = row.run;
      if (used) {
        auto& last = rows[used - 1].run;
        if (last.offset + last.length == run.offset) {
          last.length += run.length;
          continue;
        }
      }
      rows[used++].run = run;
    }
    runs.reserve(used);
    for (std::size_t i = 0; i < used; ++i)
      runs.push_back(rows[i].run);
  }
};
// Each round consists of disjoint groups. The writer receives into the
// unused tail of its pinned batch, in exactly the order used by PlanRows.
struct Strip {
  int writer;
  std::vector<std::pair<int, int>> sources;
  Selection output;

  void Exchange(std::span<Moments> data, int local, int tag) const {
    static_assert(std::is_trivially_copyable_v<Moments>);
    static_assert(volume::capacity * sizeof(Moments) <=
                  std::numeric_limits<int>::max());
    if (writer != mpi::MyProc()) {
      mpi::Send(reinterpret_cast<char const*>(data.data()),
                local * sizeof(Moments), writer, tag);
      return;
    }
    for (auto [rank, count] : sources) {
      AMREX_ALWAYS_ASSERT(local + count <= int(data.size()));
      mpi::Recv(reinterpret_cast<char*>(data.data() + local),
                count * sizeof(Moments), rank, tag);
      local += count;
    }
    AMREX_ALWAYS_ASSERT(local == output.count);
  }
};
struct Batch : Selection {
  int round = 0;
  std::unique_ptr<Strip> strip;
  using Runs = std::vector<Run>;
  using Bitmap = std::vector<std::uint8_t>;
  std::variant<Runs, Bitmap> excluded;
  bool regular = true;

  // Subsequent frames need only the union of covered and solid cells in
  // gather order. Limit retained runs to one bit per slot, rounded up to
  // a whole run. Switch to a bitmap only when runs exceed that budget.
  void PlanExclusions(std::span<std::uint8_t const> kinds) {
    constexpr int slots = 8 * sizeof(Run);
    int const limit = (count + slots - 1) / slots;
    std::vector<Run> compact;
    for (int i = 0; i < count;) {
      if (kinds[i] >= 2) {
        ++i;
        continue;
      }
      if (int(compact.size()) == limit) {
        excluded = FieldReadback::PackExclusions(kinds);
        break;
      }
      int const first = i;
      while (i < count && kinds[i] < 2)
        ++i;
      compact.push_back({first, i - first});
    }
    if (auto* runs = std::get_if<Runs>(&excluded)) {
      runs->assign(compact.begin(), compact.end());
      regular = runs->empty();
    }
    for (auto& tile : tiles)
      std::vector<Box>().swap(tile.covered);
  }
};
struct VolumeRegion {
  int level;
  Box region;
  std::vector<Batch> batches;
  int rounds;
};
using volume::capacity;
using volume::max_tiles;
using volume::side;
using Parts = std::vector<std::pair<int, Box>>;

std::vector<Batch> LocalBatches(DistributionFab const& state, Box const& region,
                                bool full_level) {
  auto const& ids = state.IndexArray();
  std::vector<Batch> result;
  // Treat consecutive x-neighbours as one unit when they fit. Splitting
  // a full-width strip would turn a contiguous slab into many short writes.
  Parts strip;
  int pending = 0;
  auto flush = [&]() {
    if (strip.empty())
      return;
    if (result.empty() || result.back().count + pending > capacity ||
        result.back().tiles.size() + strip.size() > max_tiles) {
      if (result.size() >= std::numeric_limits<int>::max())
        throw std::overflow_error("Too many scientific volume rounds");
      int const round = static_cast<int>(result.size());
      result.emplace_back().round = round;
    }
    for (auto const& [local, box] : strip) {
      result.back().tiles.emplace_back(Tile{ids[local], local, box, {}});
    }
    result.back().count += pending;
    strip.clear();
    pending = 0;
  };
  auto append = [&](int local, Box const& part) {
    amrex::BoxList tiles(part);
    tiles.maxSize(side);
    for (auto const& box : tiles.data()) {
      if (pending + box.numPts() > capacity || strip.size() == max_tiles ||
          (!strip.empty() &&
           amrex::adjCellHi(strip.back().second, 0, box.length(0)) != box))
        flush();
      strip.emplace_back(local, box);
      pending += box.numPts();
    }
  };
  // A single simplified region contains every valid box. Use the local
  // FAB order directly and leave sparse region clipping to AMReX.
  auto const& dm = state.DistributionMap();
  int const me = mpi::MyProc();
  if (full_level) {
    for (int local = 0; local < int(ids.size()); ++local)
      if (dm[ids[local]] == me)
        append(local, state.boxArray()[ids[local]]);
  } else {
    for (auto const& [id, part] : state.boxArray().intersections(region))
      if (dm[id] == me)
        append(state.localindex(id), part);
  }
  flush();

  return result;
}

void MarkCoverage(std::vector<Batch>& batches, amrex::BoxArray const* finer) {
  if (!finer)
    return;
  Parts hits;
  for (auto& batch : batches)
    for (auto& tile : batch.tiles) {
      finer->intersections(tile.box, hits);
      for (auto const& hit : hits)
        tile.covered.push_back(hit.second);
    }
}

std::vector<Batch> Batches(DistributionFab const& state, Box const& region,
                           amrex::BoxArray const* covered, bool full_level) {
  auto const& dm = state.DistributionMap();
  std::vector<Batch> result;
  std::vector<Selection::Row> rows;
  int const me = mpi::MyProc();
  auto stage = [&](volume::Window const& window, Parts& parts,
                   auto const& peers) {
    auto const& [box, round, writer] = window;
    auto& batch = result.emplace_back();
    batch.round = round;
    // Exchange leaves the writer's samples first, then receives in rank
    // order. Global block IDs fix the order within each message.
    // Only the writer consumes the global row order. Other participants
    // send a single subsequence in increasing global block order.
    if (me != writer) {
      std::erase_if(parts,
                    [&](auto const& part) { return dm[part.first] != me; });
      std::sort(parts.begin(), parts.end(),
                [](auto const& a, auto const& b) { return a.first < b.first; });
    } else {
      auto order = [&](int id) {
        int const peer = dm[id];
        return std::pair{peer == writer ? -1 : peer, id};
      };
      std::sort(parts.begin(), parts.end(), [&](auto const& a, auto const& b) {
        return order(a.first) < order(b.first);
      });
    }
    // The local tiles are the entire sender list or the writer's prefix.
    batch.count = peers.at(me).count;
    for (auto const& [id, part] : parts) {
      if (me == writer && dm[id] != me)
        break;
      batch.tiles.push_back({id, state.localindex(id), part, {}});
    }
    if (batch.count == box.numPts())
      return;
    batch.strip = std::make_unique<Strip>();
    auto& plan = *batch.strip;
    plan.writer = writer;
    if (me != writer)
      return;
    auto& out = plan.output;
    out.count = box.numPts();
    // TryStrips already counted each contributor in ascending rank order.
    for (auto const& [peer, contribution] : peers)
      if (peer != me)
        plan.sources.emplace_back(peer, contribution.count);
    out.PlanRows(rows, parts, std::mem_fn(&Parts::value_type::second));
    out.tiles.push_back({-1, -1, box, {}});
  };
  if (!volume::TryStrips(state.boxArray(), dm, region, stage)) {
    std::vector<Batch>().swap(result);
    result = LocalBatches(state, region, full_level);
  }
  MarkCoverage(result, covered);
  for (auto& batch : result)
    batch.PlanRows(rows, batch.tiles, std::mem_fn(&Tile::box));
  return result;
}

struct Workspace {
  amrex::Gpu::PinnedVector<std::uint8_t> flags;

  void Prepare(std::vector<VolumeRegion>& regions, OutputMask const& mask,
               FieldReadback& readback, int step, bool xdmf) {
    int cells = 0, masked_cells = 0;
    amrex::Long tile_size = 0;
    // The plan is reused only with the same hierarchy and EB2 mask.
    for (auto& region : regions)
      for (auto& batch : region.batches) {
        cells = std::max(cells, batch.count);
        if (batch.strip)
          cells = std::max(cells, batch.strip->output.count);
        for (auto const& tile : batch.tiles) {
          tile_size = std::max(tile_size, tile.box.numPts());
          if (!tile.covered.empty() ||
              !mask.Entries(region.level, tile.block).empty())
            batch.regular = false;
        }
        if (!batch.regular)
          masked_cells = std::max(masked_cells, batch.count);
      }
    // Only HDF5 performs ordered column encoding. Empty HDF5 selections
    // still require a slot. All formats gather the same physical values.
    std::size_t const rows = xdmf ? std::max(1, cells) : 0;
    // A local volume sink and the plane encoder never overlap. Reuse the
    // same pageable scratch for fractions on every optional-format frame.
    // XDMF needs both buffers simultaneously only when writing geometry.
    auto const encoded =
        xdmf ? ArrayCapacity::Bytes(rows, 3) : std::size_t(masked_cells);
    ArrayCapacity extra{
        xdmf ? ArrayCapacity::Bytes(masked_cells, sizeof(double)) : 0,
        ArrayCapacity::VectorBytes(masked_cells, sizeof(std::uint8_t)), 0};
    extra.Add({ArrayCapacity::Bytes(rows, sizeof(std::uint8_t) +
                                              sizeof(std::int32_t))});
    auto allocate = [&] {
      flags.resize(masked_cells, amrex::GrowthStrategy::Exact);
      if (!xdmf && encoded)
        readback.encoding.ForWrite(encoded);
    };
    readback.Prepare(tile_size, cells, masked_cells, encoded, extra, step,
                     allocate);
  }

  bool PrepareMask(amrex::BoxArray const& boxes, int level, Batch const& batch,
                   OutputMask const& mask, std::span<double> fractions) {
    bool masked = false;
    int base = 0;
    for (auto const& tile : batch.tiles) {
      auto const& box = tile.box;
      auto kinds = std::span(flags.data() + base, std::size_t(box.numPts()));
      auto fluid = fractions.empty() ? std::span<double>{}
                                     : fractions.subspan(base, box.numPts());
      masked |=
          OutputMask::FillSlice(mask.Entries(level, tile.block),
                                boxes[tile.block], box, kinds, fluid) != 0;
      for (auto const& hit : tile.covered) {
        masked = true;
        ForEachRow(hit, [&](IntVect const& start) {
          auto const slot = box.index(start);
          std::fill_n(kinds.data() + slot, hit.length(0), 0);
          if (!fluid.empty())
            std::fill_n(fluid.data() + slot, hit.length(0),
                        std::numeric_limits<double>::quiet_NaN());
        });
      }
      base += box.numPts();
    }
    return masked;
  }

  void Gather(GridLevel const& grid, int level, Batch const& batch,
              OutputMask const& mask, FieldReadback& readback,
              std::span<double> fractions) {
    if (!batch.count)
      return;
    // Regular batches use implicit full-fluid values even on the first
    // frame. Their extent may exceed the shared mask capacity.
    auto const* runs = std::get_if<Batch::Runs>(&batch.excluded);
    // A fully excluded batch always fits a single run. On later frames
    // provide the same invalid samples for strip exchange and file encoding.
    if (runs && runs->size() == 1 && runs->front().length == batch.count) {
      auto const nan = std::numeric_limits<double>::quiet_NaN();
      std::fill_n(readback.host.data(), batch.count,
                  Moments{nan, nan, nan, nan});
      return;
    }
    auto const& state = grid.state;
    auto const& reader = grid.reader;
    bool const bitmap = !runs || !runs->empty();
    std::size_t bytes = 0;
    if (bitmap) {
      // Reuse the pinned batch buffer without expanding to one byte per cell.
      bytes = (batch.count + 7) / 8;
      AMREX_ALWAYS_ASSERT(fractions.empty() && bytes <= flags.size());
      if (runs) {
        std::fill_n(flags.data(), bytes, 0);
        for (auto const& run : *runs)
          FieldReadback::ExcludeRange(flags.data(), run.offset, run.length);
      } else {
        auto const& bits = std::get<Batch::Bitmap>(batch.excluded);
        AMREX_ALWAYS_ASSERT(bits.size() == bytes);
        std::copy(bits.begin(), bits.end(), flags.begin());
      }
    } else if (!batch.regular &&
               PrepareMask(state.boxArray(), level, batch, mask, fractions)) {
      bytes = batch.count;
    }
    auto const* kinds = readback.UploadAsync({flags.data(), bytes});
    int base = 0;
    for (auto const& tile : batch.tiles) {
      if (bitmap)
        readback.GatherAsync<true>(state, reader, tile.local, tile.box, kinds,
                                   base, tile.box.numPts(), nullptr, base);
      else
        readback.GatherAsync(state, reader, tile.local, tile.box,
                             kinds ? kinds + base : nullptr, base);
      base += tile.box.numPts();
    }
    amrex::Gpu::streamSynchronize();
  }
};

// Borrowed until the synchronous encoder returns. A routed batch has
// different moment and mask selections, including on sender-only ranks.
struct VolumeRows {
  Selection const& output;
  Selection const* local_mask;
  std::span<Moments const> moments;
  std::span<double const> fractions;
  std::span<std::uint8_t const> kinds;
};

class VolumeFile : public ScientificFile {
  FieldBuffer<double>& m_values;
  // These static fields need storage only while writing the first frame.
  FieldBuffer<std::uint8_t> m_flags;
  FieldBuffer<std::int32_t> m_levels;
  struct Field : FieldDescriptor {
    series::Dataset dataset{};
  };

  // The five static scalar fields reuse the density selection on local
  // batches. Routed batches keep their local masks in a separate selection.
  class SelectedRows {
    VolumeFile& file;
    Selection const& batch;
    int components;
    Dimension size;
    series::TileSelection selection;

  public:
    SelectedRows(VolumeFile& owner, Field const& field, Box const& region,
                 Selection const& rows)
        : file(owner), batch(rows), components(field.components),
          size(Dimension(rows.count) * components),
          selection(field.dataset, region, components) {
      for (auto const& tile : batch.tiles)
        selection.Add(tile.box);
      selection.Finish(size);
    }

    template <class T, class Generate>
    void Write(Field const& field, FieldBuffer<T>& encoding, Generate generate,
               std::span<T const> ordered = {}) const {
      file.Check(field.components == components && field.dataset.Active());
      // Static scalar masks already have their on-disk representation.
      // Borrow them only for this synchronous write in local file order.
      T const* source = ordered.data();
      if (!size || !batch.runs.empty() || ordered.empty()) {
        auto* buffer = encoding.ForWrite(std::max<Dimension>(1, size));
        auto* dest = buffer;
        auto append = [&](Selection::Run run) {
          for (int i = run.offset; i < run.offset + run.length; ++i) {
            generate(i, [&](auto... values) {
              AMREX_ALWAYS_ASSERT(int(sizeof...(values)) == field.components);
              ((*dest++ = static_cast<T>(values)), ...);
            });
          }
        };
        if (batch.runs.empty())
          append({0, batch.count});
        else
          for (auto const& run : batch.runs)
            append(run);
        file.Check(dest == buffer + size);
        source = buffer;
      } else {
        file.Check(components == 1 && ordered.size() >= size);
      }
      selection.Write(field.dataset, source);
    }
  };

public:
  VolumeFile(std::string const& path, double time, int step, int first_step,
             FieldBuffer<double>& encoding)
      : ScientificFile(path, time, step, "Volume", first_step),
        m_values(encoding) {}
  template <class Visit>
  void Region(amrex::Geometry const& geom, double time, int level,
              Box const& region, int id, Visit const& visit) {
    auto dx = geom.CellSizeArray();
    auto n = region.length();
    auto name = "L" + std::to_string(level) + "_R" + std::to_string(id);
    auto group = series::OpenGroup(m_frame, name, true);
    Check(series::WriteScalar(group, "level", level));
    if (m_write_xml) {
      m_grid << "<Grid Name=\"" << name
             << "\" GridType=\"Uniform\"><Time Value=\"" << time
             << "\"/>\n<Topology TopologyType=\"3DCoRectMesh\" Dimensions=\""
             << n[2] + 1 << " " << n[1] + 1 << " " << n[0] + 1
             << "\"/><Geometry GeometryType=\"ORIGIN_DXDYDZ\"><DataItem "
                "Dimensions=\"3\" Format=\"XML\" NumberType=\"Float\" "
                "Precision=\"8\">";
    }
    for (int d = 2; d >= 0; --d) {
      auto suffix = std::to_string(d);
      double const origin =
          geom.LoEdge(region.smallEnd(d) - geom.Domain().smallEnd(d), d);
      Check(series::WriteScalar(group, "origin_" + suffix, origin));
      Check(series::WriteScalar(group, "spacing_" + suffix, dx[d]));
      Check(series::WriteScalar(group, "lower_" + suffix, region.smallEnd(d)));
      if (m_write_xml)
        m_grid << origin << " ";
    }
    if (m_write_xml) {
      m_grid << "</DataItem><DataItem Dimensions=\"3\" Format=\"XML\" "
                "NumberType=\"Float\" Precision=\"8\">"
             << dx[2] << " " << dx[1] << " " << dx[0]
             << "</DataItem></Geometry>\n";
    }
    GridFields const schema{};
    Field density{schema.density}, velocity{schema.velocity},
        fraction{schema.fraction}, kind{schema.kind}, valid{schema.valid},
        refinement{schema.level}, width{schema.width};
    Field* fields[] = {&density, &velocity,   &fraction, &kind,
                       &valid,   &refinement, &width};
    for (auto* entry : fields) {
      auto& field = *entry;
      bool vector = field.components == 3;
      Dimension dims[] = {Dimension(n[2]), Dimension(n[1]), Dimension(n[0]),
                          Dimension(field.components)};
      std::span<Dimension const> shape{dims, vector ? 4u : 3u};
      if (Writes(field.lifetime))
        field.dataset.Create(m_archive, group, field.name, field.type, shape);
      if (m_write_xml) {
        m_grid << "<Attribute Center=\"Cell\" Name=\"" << field.name
               << "\" AttributeType=\"" << (vector ? "Vector" : "Scalar")
               << "\">";
        DataItem(field.name, field.type, field.lifetime, shape, name);
        m_grid << "</Attribute>\n";
      }
    }
    if (m_write_xml)
      m_grid << "</Grid>\n";
    auto write_rows = [&](VolumeRows const& data) {
      auto const& output = data.output;
      SelectedRows rho(*this, density, region, output);
      rho.Write(density, m_values, [&](int index, auto emit) {
        GridFields::Density(data.moments[index], emit);
      });
      {
        SelectedRows speed(*this, velocity, region, output);
        speed.Write(velocity, m_values, [&](int index, auto emit) {
          GridFields::Velocity(data.moments[index], emit);
        });
      }
      if (Writes(fraction.lifetime)) {
        std::optional<SelectedRows> local;
        if (data.local_mask)
          local.emplace(*this, fraction, region, *data.local_mask);
        auto const& rows = local ? *local : rho;
        auto cell_mask = [&](Field const& field, auto& buffer, auto encode,
                             auto ordered) {
          rows.Write(
              field, buffer,
              [&](int index, auto emit) {
                encode(data.kinds.empty()
                           ? CellMask{}
                           : CellMask{data.fractions[index], data.kinds[index]},
                       emit);
              },
              ordered);
        };
        cell_mask(fraction, m_values, GridFields::Fraction, data.fractions);
        cell_mask(kind, m_flags, GridFields::Kind, data.kinds);
        cell_mask(valid, m_flags, GridFields::Valid,
                  std::span<std::uint8_t const>{});
        rows.Write(refinement, m_levels, [&](int, auto emit) {
          GridFields::Level(level, geom, emit);
        });
        rows.Write(width, m_values, [&](int, auto emit) {
          GridFields::Width(level, geom, emit);
        });
      }
    };
    visit(Writes(fraction.lifetime), m_series && !m_append, write_rows);
    for (auto* field : fields)
      if (field->dataset.Active())
        field->dataset.Close();
    Check(series::CloseGroup(group));
  }
  void Finish() {
    if (!m_series && m_write_xml)
      m_grid << "</Grid>\n";
    Publish();
  }
};
} // namespace

struct VolumePlan::Storage {
  std::vector<VolumeRegion> regions;
  Workspace work;
  std::vector<VolumeLevel> grids;
  GridSeries series;

  // A local consumer gets each tile exactly once. It sees static masks on
  // every frame, so keep coverage intersections and never PlanExclusions.
  void VisitTiles(std::span<GridLevel const> levels, OutputMask const& mask,
                  FieldReadback& readback, auto const& emit) {
    std::span<double> fractions;
    if (!work.flags.empty())
      fractions = {readback.encoding.ForWrite(work.flags.size()),
                   work.flags.size()};
    for (auto const& region : regions) {
      auto const& grid = levels[region.level];
      for (auto const& batch : region.batches) {
        work.Gather(grid, region.level, batch, mask, readback, fractions);
        std::size_t base = 0;
        for (auto const& tile : batch.tiles) {
          auto const n = std::size_t(tile.box.numPts());
          VolumeTile data{region.level,
                          tile.block,
                          tile.box,
                          grid.geometry,
                          {readback.host.data() + base, n},
                          {},
                          {}};
          if (!batch.regular) {
            data.fractions = fractions.subspan(base, n);
            data.kinds = {work.flags.data() + base, n};
          }
          emit(data);
          base += n;
        }
        AMREX_ALWAYS_ASSERT(base == batch.count);
      }
    }
  }
};
VolumePlan::VolumePlan() = default;
VolumePlan::~VolumePlan() = default;

void VolumePlan::AddStorage(SampleStorage& bytes) const {
  if (!storage)
    return;
  bytes.Add({0, CapacityBytes(storage->work.flags)});
  bytes.Add({CapacityBytes(storage->regions, storage->grids)});
  for (auto const& region : storage->regions) {
    bytes.Add({CapacityBytes(region.batches)});
    for (auto const& batch : region.batches) {
      bytes.Add({CapacityBytes(batch.tiles, batch.runs)});
      std::visit(
          [&](auto const& v) {
            bytes.host = ArrayCapacity::Sum(bytes.host, CapacityBytes(v));
          },
          batch.excluded);
      if (batch.strip) {
        auto const& s = *batch.strip;
        bytes.Add({sizeof(Strip)});
        bytes.Add({CapacityBytes(s.sources, s.output.tiles, s.output.runs)});
      }
      for (auto const& tile : batch.tiles)
        bytes.Add({CapacityBytes(tile.covered)});
    }
  }
}

void VolumePlan::Publish(VolumeRequest const& request) const {
  if (request.format == VolumeFormat::Xdmf)
    PublishSeries(request.prefix);
  else {
    AMREX_ALWAYS_ASSERT(storage);
    storage->series.Publish(request);
  }
}

void VolumePlan::Write(VolumeRequest const& request,
                       std::span<GridLevel const> levels,
                       std::vector<amrex::BoxArray> const& covered,
                       OutputMask const& mask, FieldReadback& readback,
                       int first_step) {
  bool const xdmf = request.format == VolumeFormat::Xdmf;
  BL_PROFILE("LBM.WriteVolume");
  if (!storage) {
    auto const step = levels.front().step;
    std::unique_ptr<Storage> pending;
    std::vector<int> rounds;
    // All ranks build the same region list. Finish local planning and
    // allocate the reduction buffer before agreeing on collective counts.
    auto build = [&] {
      pending = std::make_unique<Storage>();
      if (!xdmf)
        pending->grids.reserve(levels.size());
      for (int lev = 0; lev < int(levels.size()); ++lev) {
        auto const& grid = levels[lev];
        auto const& state = grid.state;
        auto const* finer = lev < int(covered.size()) ? &covered[lev] : nullptr;
        if (!xdmf) {
          auto const& ids = state.IndexArray();
          pending->grids.push_back({grid.geometry,
                                    state.boxArray(),
                                    state.DistributionMap(),
                                    grid.step,
                                    grid.time,
                                    {ids.data(), std::size_t(ids.size())}});
          auto const& domain = grid.geometry.Domain();
          auto batches = LocalBatches(state, domain, true);
          MarkCoverage(batches, finer);
          pending->regions.push_back({lev, domain, std::move(batches), 0});
          continue;
        }
        amrex::BoxList regions(state.boxArray());
        while (regions.simplify() > 0) {
        }
        for (auto const& region : regions.data()) {
          auto batches =
              Batches(state, region, finer, regions.data().size() == 1);
          int const count = batches.empty() ? 0 : batches.back().round + 1;
          pending->regions.push_back({lev, region, std::move(batches), count});
        }
      }
      if (pending->regions.size() > std::numeric_limits<int>::max())
        throw std::overflow_error("Too many scientific volume regions");
      if (!xdmf)
        return;
      rounds.reserve(pending->regions.size());
      for (auto const& region : pending->regions)
        rounds.push_back(region.rounds);
    };
    detail::CollectiveCallback(mpi::Communicator(), "volume regions", step,
                               build);
    if (!rounds.empty())
      mpi::ReduceIntMax(rounds.data(), static_cast<int>(rounds.size()));
    for (std::size_t i = 0; i < rounds.size(); ++i)
      pending->regions[i].rounds = rounds[i];
    pending->work.Prepare(pending->regions, mask, readback, step, xdmf);
    storage = std::move(pending);
  }
  if (!xdmf) {
    auto& grids = storage->grids;
    AMREX_ALWAYS_ASSERT(grids.size() == levels.size());
    for (std::size_t i = 0; i < grids.size(); ++i) {
      grids[i].step = levels[i].step;
      grids[i].time = levels[i].time;
    }
    storage->series.Write(request, grids, [&](auto const& emit) {
      storage->VisitTiles(levels, mask, readback, emit);
    });
    if (first_step < 0)
      Publish(request);
    return;
  }
  auto const& path = request.prefix;
  auto const& coarse = levels.front();
  VolumeFile file(path, coarse.time, coarse.step, first_step,
                  readback.encoding);
  auto& work = storage->work;
  FieldBuffer<double> fluid;
  int count = 0;
  for (auto& region : storage->regions) {
    auto const& grid = levels[region.level];
    auto visit = [&](bool write_static, bool cache, auto const& emit) {
      std::span<double> fractions;
      if (write_static && !work.flags.empty())
        fractions = {fluid.ForWrite(work.flags.size()), work.flags.size()};
      int const tag = mpi::SeqNum();
      auto next = region.batches.begin();
      Batch empty;
      for (int i = 0; i < region.rounds; ++i) {
        auto& batch =
            next != region.batches.end() && next->round == i ? *next++ : empty;
        work.Gather(grid, region.level, batch, mask, readback, fractions);
        if (batch.strip)
          batch.strip->Exchange(readback.host, batch.count, tag);
        auto const& output = batch.strip ? batch.strip->output
                                         : static_cast<Selection const&>(batch);
        auto const n =
            write_static && !batch.regular ? std::size_t(batch.count) : 0u;
        emit(VolumeRows{output,
                        batch.strip ? &batch : nullptr,
                        {readback.host.data(), std::size_t(output.count)},
                        fractions.first(n),
                        {work.flags.data(), n}});
        if (cache) {
          if (!batch.regular)
            batch.PlanExclusions({work.flags.data(), std::size_t(batch.count)});
          // The local selection only serves static fields on routed batches.
          if (batch.strip)
            std::vector<Batch::Run>().swap(batch.runs);
        }
      }
    };
    file.Region(grid.geometry, grid.time, region.level, region.region, count++,
                visit);
  }
  file.Finish();
  amrex::Print() << "LBM_VOLUME path=" << path << " regions=" << count << '\n';
}
} // namespace lbm3d
