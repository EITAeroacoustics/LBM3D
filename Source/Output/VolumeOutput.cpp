#include "ScientificOutput.H"
#include "FieldReadback.H"
#include "ScientificFile.H"
#include "OutputMask.H"

#include <LBM3D.H>
#include <PhysicalPopulations.H>
#include <AMReX_BLProfiler.H>
#include <AMReX_BoxList.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Print.H>
#include <algorithm>
#include <limits>
#include <tuple>

namespace lbm3d {
namespace {
namespace mpi = amrex::ParallelDescriptor;
using amrex::Box;
using amrex::IntVect;

struct Tile {
  int block;
  Box box;
  std::vector<Box> covered;
};
struct Batch {
  struct Run {
    int offset, length;
  };
  std::vector<Tile> tiles;
  std::vector<Run> runs;
  int count = 0;
  bool regular = true;

  // HDF5 visits the union of disjoint hyperslabs in [k,j,i] order.
  // Retain contiguous source ranges, not a second copy of the samples.
  void PlanRows() {
    struct Row {
      IntVect start;
      Run run;
    };
    std::vector<Row> rows;
    std::size_t n = 0;
    for (auto const& tile : tiles)
      n += tile.box.numPts() / tile.box.length(0);
    rows.reserve(n);
    for (auto const& tile : tiles) {
      auto const& box = tile.box;
      for (int q = 0; q < box.numPts(); q += box.length(0))
        rows.push_back({box.atOffset(q), {count + q, box.length(0)}});
      count += box.numPts();
    }
    std::sort(rows.begin(), rows.end(), [](Row const& a, Row const& b) {
      return std::tuple{a.start[2], a.start[1], a.start[0]} <
             std::tuple{b.start[2], b.start[1], b.start[0]};
    });
    for (auto const& row : rows) {
      if (!runs.empty() &&
          runs.back().offset + runs.back().length == row.run.offset)
        runs.back().length += row.run.length;
      else
        runs.push_back(row.run);
    }
  }
};
struct VolumeRegion {
  int level;
  Box region;
  std::vector<Batch> batches;
  int rounds;
};
struct Sample {
  Moments const& value;
  CellMask const& mask;
};

std::vector<Batch> Batches(LBM3D const& solver, Box const& region,
                           amrex::BoxArray const* covered) {
  auto const& state = solver.DistributionState();
  constexpr int side = 64;
  constexpr int capacity = side * side * side;
  std::vector<Batch> result;
  int count = 0;
  for (auto const& [id, part] : state.boxArray().intersections(region)) {
    if (state.DistributionMap()[id] != mpi::MyProc())
      continue;
    amrex::BoxList tiles(part);
    tiles.maxSize(side);
    for (auto const& box : tiles.data()) {
      if (result.empty() || count + box.numPts() > capacity ||
          result.back().tiles.size() >= 128) {
        result.emplace_back();
        count = 0;
      }
      auto& tile = result.back().tiles.emplace_back(Tile{id, box, {}});
      if (covered)
        for (auto const& hit : covered->intersections(box))
          tile.covered.push_back(hit.second);
      count += box.numPts();
    }
  }
  for (auto& batch : result)
    batch.PlanRows();
  return result;
}

struct Workspace {
  amrex::Gpu::DeviceVector<std::uint8_t> active;
  amrex::Gpu::PinnedVector<std::uint8_t> flags;
  std::vector<CellMask> masks;
  std::tuple<std::vector<double>, std::vector<std::uint8_t>,
             std::vector<std::int32_t>>
      buffers;

  void Prepare(std::vector<VolumeRegion>& regions, OutputMask const& mask,
               FieldReadback& readback) {
    int cells = 0;
    amrex::Long tile_size = 0;
    // The plan is reused only with the same hierarchy and EB2 mask.
    for (auto& region : regions)
      for (auto& batch : region.batches) {
        cells = std::max(cells, batch.count);
        for (auto const& tile : batch.tiles) {
          tile_size = std::max(tile_size, tile.box.numPts());
          if (!tile.covered.empty() ||
              !mask.Entries(region.level, tile.block).empty())
            batch.regular = false;
        }
      }
    readback.Prepare(tile_size, cells);
    masks.resize(cells);
    flags.resize(cells);
    active.resize(cells);
  }

  bool PrepareMask(amrex::BoxArray const& boxes, int level, Batch const& batch,
                   OutputMask const& mask) {
    std::fill_n(masks.begin(), batch.count, CellMask{});
    int base = 0;
    for (auto const& tile : batch.tiles) {
      auto const& box = tile.box;
      auto part = std::span(masks).subspan(base, box.numPts());
      OutputMask::FillSlice(mask.Entries(level, tile.block), boxes[tile.block],
                            box, part);
      for (auto const& hit : tile.covered)
        for (amrex::Long q = 0; q < hit.numPts(); ++q)
          part[box.index(hit.atOffset(q))] = {
              std::numeric_limits<double>::quiet_NaN(), 0};
      base += box.numPts();
    }
    bool masked = false;
    for (int i = 0; i < batch.count; ++i) {
      flags[i] = masks[i].kind >= 2;
      masked |= !flags[i];
    }
    if (masked)
      amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, flags.begin(),
                            flags.begin() + batch.count, active.begin());
    return masked;
  }

  void Gather(LBM3D const& solver, int level, Batch const& batch,
              OutputMask const& mask, bool append, FieldReadback& readback) {
    if (!batch.count)
      return;
    auto const& state = solver.DistributionState();
    auto const reader = solver.MakePhysicalPopulationReader();
    // Regular appended frames write only density and velocity. Never reuse
    // validity flags left in the shared workspace by a different batch.
    bool const masked = (!append || !batch.regular) &&
                        PrepareMask(state.boxArray(), level, batch, mask);
    int base = 0;
    for (auto const& tile : batch.tiles) {
      int local = state.localindex(tile.block);
      auto src = state[tile.block].const_array();
      auto const& box = tile.box;
      auto valid = masked ? active.data() + base : nullptr;
      auto values = readback.device.data();
      amrex::ParallelFor(
          box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            auto q = box.index(IntVect(i, j, k));
            values[q] = valid && !valid[q]
                            ? Moments{}
                            : reader.ReadMoments(src, local, i, j, k);
          });
      readback.CopyAsync(base, box.numPts());
      base += box.numPts();
    }
    amrex::Gpu::streamSynchronize();
    if (masked) {
      double const nan = std::numeric_limits<double>::quiet_NaN();
      for (int i = 0; i < batch.count; ++i)
        if (!flags[i])
          readback.host[i] = {nan, nan, nan, nan};
    }
  }
};

class VolumeFile : public ScientificFile {
  FieldReadback& m_readback;
  struct Field : FieldDescriptor {
    hid_t dataset = -1;
  };

  template <class T, class Generate>
  void Write(Field const& field, Box const& region, Batch const& batch,
             Workspace& work, Generate generate) {
    if (!Writes(field.lifetime))
      return;
    auto space = H5Dget_space(field.dataset);
    Check(space >= 0 && H5Sselect_none(space) >= 0);
    for (auto const& tile : batch.tiles) {
      auto start = tile.box.smallEnd() - region.smallEnd();
      auto length = tile.box.length();
      hsize_t offset[] = {hsize_t(start[2]), hsize_t(start[1]),
                          hsize_t(start[0]), 0};
      hsize_t count[] = {hsize_t(length[2]), hsize_t(length[1]),
                         hsize_t(length[0]), hsize_t(field.components)};
      Check(H5Sselect_hyperslab(space, H5S_SELECT_OR, offset, nullptr, count,
                                nullptr) >= 0);
    }
    hsize_t size = hsize_t(batch.count) * field.components;
    Check(H5Sget_select_npoints(space) == hssize_t(size));
    hsize_t capacity = std::max<hsize_t>(1, size);
    auto memory = H5Screate_simple(1, &capacity, nullptr);
    Check(memory >= 0);
    if (!size)
      Check(H5Sselect_none(memory) >= 0);
    auto& buffer = std::get<std::vector<T>>(work.buffers);
    if (buffer.size() < capacity)
      buffer.resize(capacity);
    auto* dest = buffer.data();
    for (auto const& run : batch.runs)
      for (int i = run.offset; i < run.offset + run.length; ++i) {
        generate(Sample{m_readback.host[i], work.masks[i]}, dest);
        dest += field.components;
      }
    Check(dest == buffer.data() + size);
    Check(H5Dwrite(field.dataset, field.type, memory, space,
                   m_archive.Transfer(), buffer.data()) >= 0);
    Check(H5Sclose(memory) >= 0 && H5Sclose(space) >= 0);
  }

public:
  VolumeFile(std::string const& path, LBM3D const& coarse, int first_step,
             FieldReadback& readback)
      : ScientificFile(path, coarse.Time(), coarse.Step(), "Volume",
                       first_step),
        m_readback(readback) {}
  void Region(LBM3D const& solver, VolumeRegion const& plan, int id,
              Workspace& work, OutputMask const& mask) {
    auto const& [level, region, batches, rounds] = plan;
    auto const& geom = solver.DomainGeometry();
    auto dx = geom.CellSizeArray();
    auto n = region.length();
    auto name = "L" + std::to_string(level) + "_R" + std::to_string(id);
    auto group = H5Gcreate2(m_frame, name.c_str(), H5P_DEFAULT, H5P_DEFAULT,
                            H5P_DEFAULT);
    Check(group >= 0);
    Attribute(group, "level", H5T_NATIVE_INT, level);
    m_grid << "<Grid Name=\"" << name
           << "\" GridType=\"Uniform\"><Time Value=\"" << solver.Time()
           << "\"/>\n<Topology TopologyType=\"3DCoRectMesh\" Dimensions=\""
           << n[2] + 1 << " " << n[1] + 1 << " " << n[0] + 1
           << "\"/><Geometry GeometryType=\"ORIGIN_DXDYDZ\"><DataItem "
              "Dimensions=\"3\" Format=\"XML\" NumberType=\"Float\" "
              "Precision=\"8\">";
    for (int d = 2; d >= 0; --d) {
      auto suffix = std::to_string(d);
      double origin = geom.ProbLo(d) +
                      (region.smallEnd(d) - geom.Domain().smallEnd(d)) * dx[d];
      Attribute(group, ("origin_" + suffix).c_str(), H5T_NATIVE_DOUBLE, origin);
      Attribute(group, ("spacing_" + suffix).c_str(), H5T_NATIVE_DOUBLE, dx[d]);
      Attribute(group, ("lower_" + suffix).c_str(), H5T_NATIVE_INT,
                region.smallEnd(d));
      m_grid << origin << " ";
    }
    m_grid << "</DataItem><DataItem Dimensions=\"3\" Format=\"XML\" "
              "NumberType=\"Float\" Precision=\"8\">"
           << dx[2] << " " << dx[1] << " " << dx[0]
           << "</DataItem></Geometry>\n";
    Field fields[] = {
        {{"rho", H5T_NATIVE_DOUBLE, 1, FieldLifetime::PerFrame}},
        {{"velocity", H5T_NATIVE_DOUBLE, 3, FieldLifetime::PerFrame}},
        {{"fluid_fraction", H5T_NATIVE_DOUBLE, 1, FieldLifetime::Static}},
        {{"cell_kind", H5T_NATIVE_UINT8, 1, FieldLifetime::Static}},
        {{"fluid_valid", H5T_NATIVE_UINT8, 1, FieldLifetime::Static}},
        {{"refinement_level", H5T_NATIVE_INT32, 1, FieldLifetime::Static}},
        {{"cell_width", H5T_NATIVE_DOUBLE, 1, FieldLifetime::Static}}};
    auto create = H5Pcreate(H5P_DATASET_CREATE);
    Check(create >= 0 && H5Pset_fill_time(create, H5D_FILL_TIME_NEVER) >= 0);
    for (auto& field : fields) {
      bool vector = field.components == 3;
      hsize_t dims[] = {hsize_t(n[2]), hsize_t(n[1]), hsize_t(n[0]),
                        hsize_t(field.components)};
      if (Writes(field.lifetime)) {
        auto space = H5Screate_simple(vector ? 4 : 3, dims, nullptr);
        Check(space >= 0);
        field.dataset = H5Dcreate2(group, field.name, field.type, space,
                                   H5P_DEFAULT, create, H5P_DEFAULT);
        Check(field.dataset >= 0 && H5Sclose(space) >= 0);
      }
      m_grid << "<Attribute Center=\"Cell\" Name=\"" << field.name
             << "\" AttributeType=\"" << (vector ? "Vector" : "Scalar")
             << "\"><DataItem Format=\"HDF\" NumberType=\""
             << (field.type == H5T_NATIVE_DOUBLE  ? "Float"
                 : field.type == H5T_NATIVE_UINT8 ? "UInt"
                                                  : "Int")
             << "\" Precision=\"" << H5Tget_size(field.type)
             << "\" Dimensions=\"" << n[2] << " " << n[1] << " " << n[0]
             << (vector ? " 3" : "") << "\">" << m_data.filename().string()
             << ":/" << Prefix(field.lifetime) << name << "/" << field.name
             << "</DataItem></Attribute>\n";
    }
    Check(H5Pclose(create) >= 0);
    m_grid << "</Grid>\n";
    Batch empty;
    for (int i = 0; i < rounds; ++i) {
      auto const& batch = i < int(batches.size()) ? batches[i] : empty;
      work.Gather(solver, level, batch, mask, m_append, m_readback);
      Write<double>(fields[0], region, batch, work,
                    [](Sample const& s, double* v) { *v = s.value.rho; });
      Write<double>(fields[1], region, batch, work,
                    [](Sample const& s, double* v) {
                      v[0] = s.value.ux;
                      v[1] = s.value.uy;
                      v[2] = s.value.uz;
                    });
      Write<double>(fields[2], region, batch, work,
                    [](Sample const& s, double* v) { *v = s.mask.fraction; });
      Write<std::uint8_t>(
          fields[3], region, batch, work,
          [](Sample const& s, std::uint8_t* v) { *v = s.mask.kind; });
      Write<std::uint8_t>(
          fields[4], region, batch, work,
          [](Sample const& s, std::uint8_t* v) { *v = s.mask.kind >= 2; });
      Write<std::int32_t>(
          fields[5], region, batch, work,
          [level](Sample const&, std::int32_t* v) { *v = level; });
      Write<double>(fields[6], region, batch, work,
                    [dx](Sample const&, double* v) { *v = dx[0]; });
    }
    for (auto& field : fields)
      if (field.dataset >= 0)
        Check(H5Dclose(field.dataset) >= 0);
    Check(H5Gclose(group) >= 0);
  }
  void Finish() {
    if (!m_series)
      m_grid << "</Grid>\n";
    Publish();
  }
};
} // namespace

struct VolumePlan::Storage {
  std::vector<VolumeRegion> regions;
  Workspace work;
};
VolumePlan::VolumePlan() = default;
VolumePlan::~VolumePlan() = default;

void VolumePlan::Write(std::string const& path,
                       std::vector<LBM3D const*> const& levels,
                       std::vector<amrex::BoxArray> const& covered,
                       OutputMask const& mask, FieldReadback& readback,
                       int first_step) {
  BL_PROFILE("LBM.WriteVolumeXdmf");
  VolumeFile file(path, *levels.front(), first_step, readback);
  if (!storage) {
    storage = std::make_unique<Storage>();
    for (int lev = 0; lev < int(levels.size()); ++lev) {
      auto const& solver = *levels[lev];
      amrex::BoxList regions(solver.DistributionState().boxArray());
      while (regions.simplify() > 0) {
      }
      for (auto const& region : regions.data()) {
        auto batches =
            Batches(solver, region,
                    lev < int(covered.size()) ? &covered[lev] : nullptr);
        int rounds = static_cast<int>(batches.size());
        mpi::ReduceIntMax(rounds);
        storage->regions.push_back({lev, region, std::move(batches), rounds});
      }
    }
    storage->work.Prepare(storage->regions, mask, readback);
  }
  int count = 0;
  for (auto const& region : storage->regions) {
    int const lev = region.level;
    file.Region(*levels[lev], region, count++, storage->work, mask);
  }
  file.Finish();
  amrex::Print() << "LBM_VOLUME path=" << path << " regions=" << count << '\n';
}
} // namespace lbm3d
