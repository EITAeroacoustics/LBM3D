#include "ScientificOutput.H"
#include "ScientificFile.H"
#include "OutputMask.H"

#include <LBM3D.H>
#include <PhysicalPopulations.H>
#include <AMReX_BLProfiler.H>
#include <AMReX_BoxList.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Print.H>
#include <limits>
#include <tuple>

namespace lbm3d {
#ifdef AMREX_USE_HDF5
namespace {
namespace mpi = amrex::ParallelDescriptor;
using amrex::Box;
using amrex::IntVect;

using Batch = VolumeRegion::Batch;
struct Sample {
  Moments value;
  CellMask mask;
};

std::vector<Batch> Batches(LBM3D const& solver, Box const& region) {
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
          result.back().size() >= 128) {
        result.emplace_back();
        count = 0;
      }
      result.back().push_back({id, box});
      count += box.numPts();
    }
  }
  return result;
}

std::vector<Sample> SampleBatch(LBM3D const& solver, int level,
                                Batch const& batch, OutputMask const& mask,
                                amrex::BoxArray const* covered) {
  auto const& state = solver.DistributionState();
  auto const reader = solver.MakePhysicalPopulationReader();
  struct Row {
    IntVect start;
    int length;
    std::size_t offset;
  };
  std::vector<Row> rows;
  std::vector<Sample> samples;
  for (auto const& tile : batch) {
    auto const& box = tile.box;
    auto const& valid = state.boxArray()[tile.block];
    auto flags = mask.Slice(level, tile.block, valid, box);
    if (covered) {
      for (auto const& hit : covered->intersections(box)) {
        if (flags.empty())
          flags.resize(box.numPts());
        for (amrex::Long q = 0; q < hit.second.numPts(); ++q)
          flags[box.index(hit.second.atOffset(q))] = {
              std::numeric_limits<double>::quiet_NaN(), 0};
      }
    }
    int local = state.localindex(tile.block);
    auto src = state[tile.block].const_array();
    amrex::Gpu::DeviceVector<CellMask> device_mask(flags.size());
    if (!flags.empty())
      amrex::Gpu::copy(amrex::Gpu::hostToDevice, flags.begin(), flags.end(),
                       device_mask.begin());
    auto const* active = flags.empty() ? nullptr : device_mask.data();
    amrex::Gpu::DeviceVector<Moments> device(box.numPts());
    auto values = device.data();
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      auto q = box.index(IntVect(i, j, k));
      values[q] = active && active[q].kind < 2
                      ? Moments{}
                      : reader.ReadMoments(src, local, i, j, k);
    });
    std::vector<Moments> host(box.numPts());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, device.begin(), device.end(),
                     host.begin());
    auto base = samples.size();
    for (std::size_t q = 0; q < host.size(); ++q) {
      auto flag = flags.empty() ? CellMask{} : flags[q];
      if (flag.kind < 2) {
        double nan = std::numeric_limits<double>::quiet_NaN();
        host[q] = {nan, nan, nan, nan};
      }
      samples.push_back({host[q], flag});
      if (q % box.length(0) == 0)
        rows.push_back({box.atOffset(q), box.length(0), base + q});
    }
  }
  // HDF5 visits a union of disjoint hyperslabs in [k,j,i] order,
  // regardless of the order of local AMReX blocks.
  std::sort(rows.begin(), rows.end(), [](Row const& a, Row const& b) {
    return std::tuple{a.start[2], a.start[1], a.start[0]} <
           std::tuple{b.start[2], b.start[1], b.start[0]};
  });
  std::vector<Sample> ordered;
  ordered.reserve(samples.size());
  for (auto const& row : rows)
    ordered.insert(ordered.end(), samples.begin() + row.offset,
                   samples.begin() + row.offset + row.length);
  return ordered;
}

class VolumeFile : public ScientificFile {
  struct Field {
    char const* name;
    hid_t type;
    int components;
    hid_t dataset = -1;
  };

  template <class T, class Generate>
  void Write(Field const& field, Box const& region, Batch const& batch,
             std::vector<Sample> const& samples, Generate generate) {
    auto space = H5Dget_space(field.dataset);
    Check(space >= 0 && H5Sselect_none(space) >= 0);
    for (auto const& tile : batch) {
      auto start = tile.box.smallEnd() - region.smallEnd();
      auto length = tile.box.length();
      hsize_t offset[] = {hsize_t(start[2]), hsize_t(start[1]),
                          hsize_t(start[0]), 0};
      hsize_t count[] = {hsize_t(length[2]), hsize_t(length[1]),
                         hsize_t(length[0]), hsize_t(field.components)};
      Check(H5Sselect_hyperslab(space, H5S_SELECT_OR, offset, nullptr, count,
                                nullptr) >= 0);
    }
    hsize_t size = samples.size() * field.components;
    Check(H5Sget_select_npoints(space) == hssize_t(size));
    hsize_t capacity = std::max<hsize_t>(1, size);
    auto memory = H5Screate_simple(1, &capacity, nullptr);
    Check(memory >= 0);
    if (!size)
      Check(H5Sselect_none(memory) >= 0);
    std::vector<T> buffer(capacity);
    for (std::size_t i = 0; i < samples.size(); ++i)
      generate(samples[i], buffer.data() + i * field.components);
    Check(H5Dwrite(field.dataset, field.type, memory, space, m_transfer,
                   buffer.data()) >= 0);
    Check(H5Sclose(memory) >= 0 && H5Sclose(space) >= 0);
  }

public:
  using ScientificFile::ScientificFile;
  void Region(LBM3D const& solver, VolumeRegion const& plan, int id,
              OutputMask const& mask, amrex::BoxArray const* covered) {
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
    Field fields[] = {{"rho", H5T_NATIVE_DOUBLE, 1},
                      {"velocity", H5T_NATIVE_DOUBLE, 3},
                      {"fluid_fraction", H5T_NATIVE_DOUBLE, 1},
                      {"cell_kind", H5T_NATIVE_UINT8, 1},
                      {"fluid_valid", H5T_NATIVE_UINT8, 1},
                      {"refinement_level", H5T_NATIVE_INT32, 1},
                      {"cell_width", H5T_NATIVE_DOUBLE, 1}};
    auto create = H5Pcreate(H5P_DATASET_CREATE);
    Check(create >= 0 && H5Pset_fill_time(create, H5D_FILL_TIME_NEVER) >= 0);
    for (auto& field : fields) {
      bool vector = field.components == 3;
      hsize_t dims[] = {hsize_t(n[2]), hsize_t(n[1]), hsize_t(n[0]),
                        hsize_t(field.components)};
      if (!m_append || Dynamic(field.name)) {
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
             << ":/" << Prefix(field.name) << name << "/" << field.name
             << "</DataItem></Attribute>\n";
    }
    Check(H5Pclose(create) >= 0);
    m_grid << "</Grid>\n";
    Batch empty;
    for (int i = 0; i < rounds; ++i) {
      auto const& batch = i < int(batches.size()) ? batches[i] : empty;
      auto rows = SampleBatch(solver, level, batch, mask, covered);
      Write<double>(fields[0], region, batch, rows,
                    [](Sample const& s, double* v) { *v = s.value.rho; });
      Write<double>(fields[1], region, batch, rows,
                    [](Sample const& s, double* v) {
                      v[0] = s.value.ux;
                      v[1] = s.value.uy;
                      v[2] = s.value.uz;
                    });
      if (m_append)
        continue;
      Write<double>(fields[2], region, batch, rows,
                    [](Sample const& s, double* v) { *v = s.mask.fraction; });
      Write<std::uint8_t>(
          fields[3], region, batch, rows,
          [](Sample const& s, std::uint8_t* v) { *v = s.mask.kind; });
      Write<std::uint8_t>(
          fields[4], region, batch, rows,
          [](Sample const& s, std::uint8_t* v) { *v = s.mask.kind >= 2; });
      Write<std::int32_t>(
          fields[5], region, batch, rows,
          [level](Sample const&, std::int32_t* v) { *v = level; });
      Write<double>(fields[6], region, batch, rows,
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
#endif

void WriteVolumeXdmf(std::string const& path,
                     std::vector<LBM3D const*> const& levels,
                     std::vector<amrex::BoxArray> const& covered,
                     OutputMask const& mask, std::vector<VolumeRegion>& plan,
                     int first_step) {
#ifdef AMREX_USE_HDF5
  BL_PROFILE("LBM.WriteVolumeXdmf");
  VolumeFile file(path, levels.front()->Time(), levels.front()->Step(),
                  "Volume", first_step);
  if (plan.empty()) {
    for (int lev = 0; lev < int(levels.size()); ++lev) {
      auto const& solver = *levels[lev];
      amrex::BoxList regions(solver.DistributionState().boxArray());
      while (regions.simplify() > 0) {
      }
      for (auto const& region : regions.data()) {
        auto batches = Batches(solver, region);
        int rounds = static_cast<int>(batches.size());
        mpi::ReduceIntMax(rounds);
        plan.push_back({lev, region, std::move(batches), rounds});
      }
    }
  }
  int count = 0;
  for (auto const& region : plan) {
    int const lev = region.level;
    file.Region(*levels[lev], region, count++, mask,
                lev < int(covered.size()) ? &covered[lev] : nullptr);
  }
  file.Finish();
  amrex::Print() << "LBM_VOLUME path=" << path << " regions=" << count << '\n';
#else
  amrex::Abort("XDMF output requires AMReX_HDF5=ON.");
#endif
}
} // namespace lbm3d
