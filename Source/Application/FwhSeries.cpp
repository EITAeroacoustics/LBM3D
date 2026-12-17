#include "FwhSeries.H"
#include "../CaseIO/FwhIntegrity.H"
#include <LBM3D.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <sstream>

namespace lbm3d::fwh {
namespace mpi = amrex::ParallelDescriptor;
namespace {
void Require(bool ok, std::string const& operation) {
  if (!ok)
    amrex::Abort("FW-H HDF5: " + operation);
}
// A rank with a failed selection must not leave its peers inside H5Dwrite.
// A failed collective invalidates the segment, even if rank zero succeeded.
void Together(bool ok, std::string const& operation) {
  int failed = !ok;
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX,
                               mpi::Communicator()));
  Require(!failed, operation);
}
void Attribute(hid_t object, char const* key, hid_t disk, hid_t native,
               void const* data, hsize_t size = 1) {
  auto space =
      size == 1 ? H5Screate(H5S_SCALAR) : H5Screate_simple(1, &size, nullptr);
  auto attr = H5Acreate2(object, key, disk, space, H5P_DEFAULT, H5P_DEFAULT);
  Require(attr >= 0 && H5Awrite(attr, native, data) >= 0 &&
              H5Aclose(attr) >= 0 && H5Sclose(space) >= 0,
          key);
}
void Integer(hid_t object, char const* key, Count value) {
  Attribute(object, key, H5T_STD_I64LE, H5T_NATIVE_INT64, &value);
}
void Real(hid_t object, char const* key, double value) {
  Attribute(object, key, H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, &value);
}
void Text(hid_t object, char const* key, std::string const& value) {
  auto type = H5Tcopy(H5T_C_S1);
  Require(!value.empty() && H5Tset_size(type, value.size()) >= 0 &&
              H5Tset_cset(type, H5T_CSET_UTF8) >= 0 &&
              H5Tset_strpad(type, H5T_STR_NULLPAD) >= 0,
          key);
  Attribute(object, key, type, type, value.data());
  Require(H5Tclose(type) >= 0, key);
}
hid_t Open(Series const& s, std::string const& path, bool geometry) {
  auto access = H5Pcreate(H5P_FILE_ACCESS);
  Require(access >= 0 &&
              H5Pset_fapl_mpio(access, mpi::Communicator(), MPI_INFO_NULL) >= 0,
          "MPIO");
  auto file =
      H5Fcreate((path + ".partial").c_str(), H5F_ACC_EXCL, H5P_DEFAULT, access);
  Together(file >= 0 && H5Pclose(access) >= 0,
           "exclusive create " + path + ".partial");
  Text(file, "format", geometry ? "LBM3D_FWH_GEOMETRY" : "LBM3D_FWH_SAMPLES");
  Integer(file, "layout_version", 2);
  Integer(file, "level", s.level);
  Text(file, "components", "rho ux uy uz");
  Text(file, "run_id", s.run);
  Text(file, "geometry_id", s.geometry);
  Text(file, "layout_id", s.layout);
  return file;
}
hid_t Transfer() {
  auto x = H5Pcreate(H5P_DATASET_XFER);
  Require(x >= 0 && H5Pset_dxpl_mpio(x, H5FD_MPIO_COLLECTIVE) >= 0,
          "collective transfer");
  return x;
}
void Close(hid_t file, hid_t transfer, std::string const& path) {
  Together(H5Pclose(transfer) >= 0 &&
               H5Fget_obj_count(file, H5F_OBJ_ALL | H5F_OBJ_LOCAL) == 1,
           "unclosed handles " + path);
  Together(H5Fflush(file, H5F_SCOPE_GLOBAL) >= 0, "flush " + path);
  Together(H5Fclose(file) >= 0, "close " + path);
  Publish(path);
}
void Store(hid_t dataset, hid_t native, hid_t transfer, hid_t selection,
           Count count, void const* data, IoStats* stats = nullptr,
           int kind = 0) {
  hsize_t capacity = std::max<Count>(1, count);
  auto memory = H5Screate_simple(1, &capacity, nullptr);
  Together(memory >= 0 && (count || H5Sselect_none(memory) >= 0) &&
               H5Sget_select_npoints(selection) == count &&
               H5Sget_select_npoints(memory) == count,
           "inconsistent selected element count");
  double dummy = 0;
  bool complete = H5Dwrite(dataset, native, memory, selection, transfer,
                           count ? data : &dummy) >= 0;
#if LBM_ENABLE_TEST_HOOKS
  // Inject a rank-local field error after the collective returns.
  if (stats && kind == 0) {
    if (auto fail = std::getenv("LBM_TEST_FWH_FAIL_WRITE_RANK"))
      if (std::to_string(mpi::MyProc()) == fail)
        complete = false;
  }
#endif
  Together(complete, "collective write");
  if (stats) {
    H5D_mpio_actual_io_mode_t mode;
    std::uint32_t local = 0, global = 0;
    Require(H5Pget_mpio_actual_io_mode(transfer, &mode) >= 0 &&
                unsigned(mode) < 5 &&
                H5Pget_mpio_no_collective_cause(transfer, &local, &global) >= 0,
            "actual MPIO mode");
    auto bucket = count ? kind : 2;
    ++stats->modes[bucket][mode];
    stats->cause[bucket] |= local;
  }
  Require(H5Sclose(memory) >= 0 && H5Sclose(selection) >= 0, "close selection");
}
hid_t Fixed(hid_t parent, char const* key, hid_t disk, Count rows, int width) {
  hsize_t shape[] = {hsize_t(rows), hsize_t(width)};
  auto space = H5Screate_simple(width == 1 ? 1 : 2, shape, nullptr);
  auto dataset = H5Dcreate2(parent, key, disk, space, H5P_DEFAULT, H5P_DEFAULT,
                            H5P_DEFAULT);
  Require(dataset >= 0 && H5Sclose(space) >= 0, key);
  return dataset;
}
hid_t Slice(hid_t dataset, Count first, Count count, int width) {
  auto space = H5Dget_space(dataset);
  hsize_t origin[] = {hsize_t(first), 0},
          size[] = {hsize_t(count), hsize_t(width)};
  Require(space >= 0 &&
              (count ? H5Sselect_hyperslab(space, H5S_SELECT_SET, origin,
                                           nullptr, size, nullptr)
                     : H5Sselect_none(space)) >= 0,
          "row selection");
  return space;
}
template <class T>
void Column(hid_t parent, hid_t transfer, char const* key, hid_t disk,
            hid_t native, Count rows, Count first, std::vector<T> const& values,
            int width = 1) {
  auto dataset = Fixed(parent, key, disk, rows, width);
  Count const n = values.size() / width;
  Require(n * width == Count(values.size()) && first + n <= rows, key);
  Count peak = 0;
  BL_MPI_REQUIRE(
      MPI_Allreduce(&n, &peak, 1, MPI_INT64_T, MPI_MAX, mpi::Communicator()));
  constexpr Count block = 1 << 24;
  for (Count pos = 0; pos < peak; pos += block) {
    Count count = std::clamp<Count>(n - pos, 0, block);
    Store(dataset, native, transfer, Slice(dataset, first + pos, count, width),
          count * width, count ? values.data() + pos * width : nullptr);
  }
  Require(H5Dclose(dataset) >= 0, key);
}
void SurfaceData(hid_t root, hid_t transfer, Surface const& face, Span span) {
  auto const& m = face.mesh;
  auto object = H5Gcreate2(root, face.name.c_str(), H5P_DEFAULT, H5P_DEFAULT,
                           H5P_DEFAULT);
  Require(object >= 0, face.name);
  for (auto const& [key, value] : m.text)
    Text(object, key.c_str(), value);
  for (auto const& [key, value] : m.numbers)
    Attribute(object, key.c_str(), H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE,
              value.data(), value.size());
  if (m.text.at("type") == "implicit")
    Attribute(object, "search_explicit", H5T_STD_U8LE, H5T_NATIVE_UINT8,
              &m.search_explicit);
  Count n = face.global_count, start = span.start - face.first;
  Integer(object, "first_surfel", face.first);
  Integer(object, "surfel_count", n);
  Column(object, transfer, "vertices", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE,
         m.vertex_count, m.vertex_begin, m.vertices, 3);
  Column(object, transfer, "vertex_id", H5T_STD_I64LE, H5T_NATIVE_INT64,
         m.vertex_count, m.vertex_begin, m.vertex_ids);
  Column(object, transfer, "connectivity", H5T_STD_I64LE, H5T_NATIVE_INT64,
         span.links, span.link_start, m.connectivity);
  std::vector<Count> offsets = m.offsets;
  for (auto& item : offsets)
    item += span.link_start;
  if (span.size && start + span.size == n)
    offsets.push_back(span.links);
  Column(object, transfer, "offsets", H5T_STD_I64LE, H5T_NATIVE_INT64, n + 1,
         start, offsets);
  Column(object, transfer, "patch_id", H5T_STD_U8LE, H5T_NATIVE_UINT8, n, start,
         m.patches);
  Column(object, transfer, "area", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, n, start,
         m.areas);
  std::vector<Count> ids, cells;
  Integer(object, "cut_level", m.cut_level);
  std::vector<int> levels, minimum, maximum, counts, methods;
  std::vector<double> amplification, smallest;
  std::vector<double> centers;
  for (auto const& point : face.points) {
    ids.push_back(point.id);
    levels.push_back(point.level);
    auto const& st = point.stencil;
    int lo = INT_MAX, hi = -1;
    double l1 = 0, mn = st.sources[0].weight;
    for (int j = 0; j < st.count; ++j) {
      auto const& src = st.sources[j];
      lo = std::min(lo, src.level);
      hi = std::max(hi, src.level);
      l1 += std::abs(src.weight);
      mn = std::min(mn, src.weight);
    }
    minimum.push_back(lo);
    maximum.push_back(hi);
    counts.push_back(st.count);
    methods.push_back(st.mixed);
    amplification.push_back(l1);
    smallest.push_back(mn);
    for (int d = 0; d < 3; ++d) {
      cells.push_back(point.cell[d]);
      centers.push_back(point.centroid[d]);
    }
  }
  Column(object, transfer, "surfel_id", H5T_STD_I64LE, H5T_NATIVE_INT64, n,
         start, ids);
  Column(object, transfer, "cell", H5T_STD_I64LE, H5T_NATIVE_INT64, n, start,
         cells, 3);
  Column(object, transfer, "centroid", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, n,
         start, centers, 3);
  Column(object, transfer, "level", H5T_STD_I32LE, H5T_NATIVE_INT, n, start,
         levels);
  Column(object, transfer, "support_level_min", H5T_STD_I32LE, H5T_NATIVE_INT,
         n, start, minimum);
  Column(object, transfer, "support_level_max", H5T_STD_I32LE, H5T_NATIVE_INT,
         n, start, maximum);
  Column(object, transfer, "support_count", H5T_STD_I32LE, H5T_NATIVE_INT, n,
         start, counts);
  Column(object, transfer, "interpolation_type", H5T_STD_I32LE, H5T_NATIVE_INT,
         n, start, methods);
  Column(object, transfer, "weight_l1", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, n,
         start, amplification);
  Column(object, transfer, "min_weight", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, n,
         start, smallest);
  Require(H5Gclose(object) >= 0, face.name);
}
void Axes(Series& s) {
  auto steps = Fixed(s.file, "level_step", H5T_STD_I64LE, s.written, 1);
  auto times = Fixed(s.file, "time", H5T_IEEE_F64LE, s.written, 1);
  constexpr Count block = 65536;
  for (Count pos = 0; pos < s.written; pos += block) {
    Count n = mpi::IOProcessor() ? std::min(block, s.written - pos) : 0;
    std::vector<Count> step(n);
    std::vector<double> time(n);
    for (Count j = 0; j < n; ++j) {
      step[j] = s.first + (pos + j) * s.clock.interval;
      time[j] = step[j] * s.dt;
      s.checksums[0] ^= fwh_integrity::Axis(pos + j, step[j], time[j]);
    }
    Store(steps, H5T_NATIVE_INT64, s.transfer, Slice(steps, pos, n, 1), n,
          step.data(), &s.stats, 1);
    Store(times, H5T_NATIVE_DOUBLE, s.transfer, Slice(times, pos, n, 1), n,
          time.data(), &s.stats, 1);
  }
  Require(H5Dclose(steps) >= 0 && H5Dclose(times) >= 0, "close time axes");
}
} // namespace
void Series::Geometry(Group const& group, input::FwhOutput const& options,
                      double coarse_dt) {
  auto path = directory + "/geometry.h5";
  auto out = Open(*this, path, true), x = Transfer();
  checksums.resize(spans.size() + 1);
  Integer(out, "integrity_version", 1);
  Text(out, "units", "dimensionless");
  Text(out, "frame", "inertial");
  Text(out, "association", "surfel_centroid");
  Text(out, "group_name", name);
  Text(out, "source", "lbm3d");
  Real(out, "dt0", coarse_dt);
  Real(out, "level_dt", dt);
  Real(out, "sound_speed", 1. / std::sqrt(3.));
  Real(out, "reference_density", *options.density);
  Attribute(out, "reference_velocity", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE,
            options.velocity.data(), 3);
  Integer(out, "start_step", clock.start);
  Integer(out, "interval_steps", clock.interval);
  auto const spec =
      std::find_if(options.groups.begin(), options.groups.end(),
                   [&](auto const& item) { return item.name == name; });
  Require(spec != options.groups.end(), "missing clock for " + name);
  Integer(out, "end_step", spec->end_l0_step ? clock.end : -1);
  Integer(out, "surfel_count", rows);
  if (restart >= 0) {
    Integer(out, "restart_coarse_step", restart);
    Integer(out, "sequence_first_step", sequence);
    if (!parent.run.empty()) {
      Text(out, "parent_seal", parent.seal);
      Text(out, "parent_run_id", parent.run);
      Text(out, "parent_geometry_id", geometry);
      Text(out, "parent_layout_id", parent.layout);
      Text(out, "parent_directory", parent.directory);
      Integer(out, "parent_part_count", parent.parts);
      Integer(out, "parent_frame_count", parent.frames);
      Integer(out, "parent_last_step", parent.last);
    }
  }
  std::string names;
  auto root =
      H5Gcreate2(out, "surfaces", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  Require(root >= 0, "surfaces");
  for (std::size_t i = 0; i < spans.size(); ++i) {
    auto const& face = group.surfaces[i];
    if (i)
      names += ' ';
    names += face.name;
    SurfaceData(root, x, face, spans[i]);
  }
  Require(H5Gclose(root) >= 0, "close surfaces");
  Text(out, "surface_names", names);
  Close(out, x, path);
}
std::string Series::Path() const {
  std::ostringstream out;
  out << directory << "/samples_" << std::setw(6) << std::setfill('0') << parts
      << ".h5";
  return out.str();
}
void Series::Write(Count frames, Count offset, Count count, bool extend) {
  double start = amrex::second();
  if (file < 0) {
    before_open(frames);
    file = Open(*this, Path(), false);
    transfer = Transfer();
    Integer(file, "part_index", parts);
    hsize_t dims[] = {0, hsize_t(rows), 4},
            maximum[] = {H5S_UNLIMITED, hsize_t(rows), 4},
            chunk[] = {1, hsize_t(width), 4};
    auto space = H5Screate_simple(3, dims, maximum);
    auto properties = H5Pcreate(H5P_DATASET_CREATE);
    Require(space >= 0 && properties >= 0 &&
                // All logical rows are written before the volume is published.
                H5Pset_fill_time(properties, H5D_FILL_TIME_NEVER) >= 0 &&
                H5Pset_chunk(properties, 3, chunk) >= 0,
            "sample chunks");
    samples = H5Dcreate2(file, "samples", H5T_IEEE_F64LE, space, H5P_DEFAULT,
                         properties, H5P_DEFAULT);
    Require(samples >= 0 && H5Sclose(space) >= 0 && H5Pclose(properties) >= 0,
            "create samples");
  }
  hsize_t dims[] = {hsize_t(written + frames), hsize_t(rows), 4};
  if (extend)
    Together(H5Dset_extent(samples, dims) >= 0, "extend samples");
  auto const prepared = amrex::second();
  stats.prepare += prepared - start;
  auto selected = H5Dget_space(samples);
  Require(selected >= 0 && H5Sselect_none(selected) >= 0, "clear selection");
  // Each span is in increasing file order. Clipping the same local interval
  // against all surfaces preserves [time][local row][component] in memory.
  Count cursor = 0;
  std::size_t surface = 0;
  for (auto span : spans) {
    ++surface;
    Count lo = std::max(cursor, offset),
          hi = std::min(cursor + span.size, offset + count);
    if (lo < hi) {
      hsize_t origin[] = {hsize_t(written), hsize_t(span.start + (lo - cursor)),
                          0};
      hsize_t size[] = {hsize_t(frames), hsize_t(hi - lo), 4};
      for (Count f = 0; f < frames; ++f)
        for (Count j = 0; j < hi - lo; ++j) {
          auto const& value = buffer[f * count + (lo - offset) + j];
          checksums[surface] ^=
              fwh_integrity::Row(written + f, origin[1] + j, value.rho,
                                 value.ux, value.uy, value.uz);
        }
      if (checkpointing)
        for (Count f = 0; f < frames; ++f)
          Accumulate(buffer.data() + f * count + (lo - offset), hi - lo, parts,
                     written + f, origin[1]);
      Require(H5Sselect_hyperslab(selected, H5S_SELECT_OR, origin, nullptr,
                                  size, nullptr) >= 0,
              "select samples");
    }
    cursor += span.size;
  }
  auto const selected_at = amrex::second();
  stats.select += selected_at - prepared;
  Store(samples, H5T_NATIVE_DOUBLE, transfer, selected, frames * count * 4,
        buffer.data(), &stats);
  auto const stored = amrex::second();
  stats.store += stored - selected_at;
  stats.write += stored - start;
  ++stats.batches;
}
void Series::Receive(Group const& group, LBM3D const& solver, Macro const* data,
                     std::size_t n) {
  Count step = solver.Step();
  Require(buffered < resident &&
              step == (total ? last + clock.interval : begin) &&
              solver.Time() == step * dt,
          "clock mismatch " + name);
  if (!written && !buffered)
    first = step;
  Count offset = round * group.row_limit, count = n;
  Require(count == std::clamp<Count>(local - offset, 0, group.row_limit),
          "round size " + name);
  if (count) {
    auto start = amrex::second();
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, data, data + n,
                     buffer.begin() + buffered * local);
    stats.copy += amrex::second() - start;
  }
  if (group.rounds > 1) {
    Write(1, offset, count, !round);
    if (++round < group.rounds)
      return;
    round = 0;
    ++written;
  } else if (++buffered == batch) {
    Write(buffered, 0, local, true);
    written += buffered;
    buffered = 0;
  }
  ++total;
  last = step;
  if (written + buffered == limit || clock.end - step < clock.interval)
    Seal();
}
void Series::Seal() {
  if (!written && !buffered)
    return;
  if (buffered) {
    Write(buffered, 0, local, true);
    written += buffered;
    buffered = 0;
  }
  auto start = amrex::second();
  hsize_t shape[3];
  auto space = H5Dget_space(samples);
  Together(!round && written <= limit &&
               last == first + (written - 1) * clock.interval &&
               H5Sget_simple_extent_dims(space, shape, nullptr) == 3 &&
               shape[0] == hsize_t(written) && shape[1] == hsize_t(rows) &&
               shape[2] == 4,
           "incomplete volume");
  Require(H5Sclose(space) >= 0 && H5Dclose(samples) >= 0, "close samples");
  Axes(*this);
  Require(checksums.size() <= INT_MAX, "too many surfaces");
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, checksums.data(),
                               int(checksums.size()), MPI_UINT64_T, MPI_BXOR,
                               mpi::Communicator()));
  std::string words;
  for (auto checksum : checksums)
    words += fwh_integrity::Hex(checksum);
  Text(file, "integrity", words);
  seal = fwh_integrity::Extend(seal, parts, written, words);
  Text(file, "prefix_seal", fwh_integrity::Hex(seal));
  std::fill(checksums.begin(), checksums.end(), 0);
  Integer(file, "frame_count", written);
  Close(file, transfer, Path());
  double times[] = {stats.copy,    stats.write,  amrex::second() - start,
                    stats.prepare, stats.select, stats.store};
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, times, 6, MPI_DOUBLE, MPI_MAX,
                               mpi::Communicator()));
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, stats.modes, 15, MPI_INT64_T,
                               MPI_SUM, mpi::Communicator()));
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, stats.cause, 3, MPI_UNSIGNED,
                               MPI_BOR, mpi::Communicator()));
  std::ostringstream report;
  report << "FWH_PART group=" << name << " part=" << parts
         << " frames=" << written << " first=" << first << " last=" << last
         << " max_copy_s=" << times[0] << " max_write_s=" << times[1]
         << " max_seal_s=" << times[2] << " batches=" << stats.batches
         << " max_prepare_s=" << times[3] << " max_select_digest_s=" << times[4]
         << " max_store_s=" << times[5];
  for (int i = 0; i < 3; ++i) {
    auto const label = i == 0 ? "fields" : i == 1 ? "axes" : "empty";
    report << " " << label << "_modes=";
    for (int j = 0; j < 5; ++j)
      report << (j ? "," : "") << stats.modes[i][j];
    report << " " << label << "_cause=" << stats.cause[i];
  }
  amrex::Print() << report.str() << "\n";
  stats = {};
  ++parts;
  file = samples = transfer = -1;
  written = 0;
  first = -1;
}
} // namespace lbm3d::fwh
