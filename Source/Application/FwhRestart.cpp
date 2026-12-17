#include "FwhOutput.H"
#include "FwhSeries.H"
#include "../CaseIO/FwhIntegrity.H"
#include "Checkpoint.H"
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>

namespace lbm3d::fwh {
namespace mpi = amrex::ParallelDescriptor;
namespace fs = std::filesystem;
namespace {
void Require(bool valid, std::string const& why) {
  if (!valid)
    amrex::Abort("FW-H restart: " + why);
}
Count Frames(Count start, Count end, Count interval) {
  return end < start ? 0 : 1 + (end - start) / interval;
}
Count After(Clock clock, Count step) {
  auto n = Frames(clock.start, step, clock.interval);
  // Both readers reconstruct this step even for a zero-volume segment.
  // Test before multiplying, including when the window already ended.
  constexpr Count max_step = Count(1) << 53;
  Require(clock.start <= max_step &&
              (!n || clock.interval <= (max_step - clock.start) / n),
          "next sample step exceeds 2^53: start_step=" +
              std::to_string(clock.start) +
              " interval=" + std::to_string(clock.interval) +
              " restart_level_step=" + std::to_string(step));
  return clock.start + n * clock.interval;
}
std::uint64_t Combine(std::uint64_t local) {
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &local, 1, MPI_UINT64_T, MPI_BXOR,
                               mpi::Communicator()));
  return local;
}
// Only the immutable geometry is read back at creation. Fixed block numbers
// make its fingerprint independent of the number of checking ranks.
std::uint64_t GeometryDigest(std::string const& path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  Count length = input.tellg();
  Require(length > 0, "cannot open " + path);
  constexpr Count size = 1 << 20;
  std::vector<char> bytes(std::min(size, length));
  std::uint64_t local = 0;
  for (Count offset = size * mpi::MyProc(); offset < length;
       offset += size * mpi::NProcs()) {
    Count n = std::min(length - offset, size);
    input.seekg(offset);
    Require(bool(input.read(bytes.data(), n)), path);
    local ^= case_io::Digest(bytes.data(), n, offset);
  }
  return Combine(local);
}
std::string Hint(std::string const& child, std::string const& parent) {
  auto relative = fs::absolute(parent).lexically_normal().lexically_relative(
      fs::absolute(child).lexically_normal());
  return relative.empty() ? parent : relative.string();
}
std::string Resolve(std::string const& base, std::string const& hint) {
  return (fs::path(base) / hint).lexically_normal().string();
}
std::string Surfaces(input::FwhGroup const& spec) {
  std::string names;
  for (auto const& name : spec.surfaces) {
    if (!names.empty())
      names += " ";
    names += name;
  }
  return names;
}
// Check scalar shape before reading an untrusted HDF5 attribute.
hid_t Attribute(hid_t file, char const* name) {
  auto attr = H5Aopen(file, name, H5P_DEFAULT);
  auto space = H5Aget_space(attr);
  Require(space >= 0 && H5Sget_simple_extent_type(space) == H5S_SCALAR &&
              H5Sclose(space) >= 0,
          name);
  return attr;
}
Count Integer(hid_t file, char const* name) {
  auto attr = Attribute(file, name);
  auto type = H5Aget_type(attr);
  Count value;
  Require(H5Tequal(type, H5T_STD_I64LE) > 0 &&
              H5Aread(attr, H5T_NATIVE_INT64, &value) >= 0 &&
              H5Tclose(type) >= 0 && H5Aclose(attr) >= 0,
          name);
  return value;
}
std::string Text(hid_t file, char const* name) {
  auto attr = Attribute(file, name);
  auto type = H5Aget_type(attr);
  auto size = H5Tget_size(type);
  Require(H5Tget_class(type) == H5T_STRING && H5Tis_variable_str(type) == 0 &&
              size && size <= (1 << 24),
          name);
  std::string value(size, '\0');
  Require(H5Aread(attr, type, value.data()) >= 0 && H5Tclose(type) >= 0 &&
              H5Aclose(attr) >= 0,
          name);
  return value;
}
hid_t Open(std::string const& path, Series const& s, Prefix const& prefix,
           bool geometry) {
  auto access = H5Pcreate(H5P_FILE_ACCESS);
  Require(H5Pset_fapl_mpio(access, mpi::Communicator(), MPI_INFO_NULL) >= 0,
          path);
  auto file = H5Fopen(path.c_str(), H5F_ACC_RDONLY, access);
  Require(file >= 0 && H5Pclose(access) >= 0 &&
              Text(file, "format") ==
                  (geometry ? "LBM3D_FWH_GEOMETRY" : "LBM3D_FWH_SAMPLES") &&
              Integer(file, "layout_version") == 2 &&
              Integer(file, "level") == s.level &&
              Text(file, "components") == "rho ux uy uz" &&
              Text(file, "run_id") == prefix.run &&
              Text(file, "geometry_id") == s.geometry &&
              Text(file, "layout_id") == prefix.layout,
          "invalid identity " + path);
  return file;
}
hid_t Dataset(hid_t file, char const* name, hid_t type,
              std::vector<hsize_t> const& expected, std::string const& path) {
  auto data = H5Dopen2(file, name, H5P_DEFAULT);
  auto properties = H5Dget_create_plist(data);
  Require(properties >= 0 && H5Pget_nfilters(properties) == 0, path);
  if (expected.size() == 3) {
    hsize_t chunks[3];
    auto blocks = 1 + (expected[1] - 1) / 32768;
    Require(H5Pget_chunk(properties, 3, chunks) == 3 && chunks[0] == 1 &&
                chunks[1] == 1 + (expected[1] - 1) / blocks && chunks[2] == 4,
            "invalid chunks " + path);
  }
  Require(H5Pclose(properties) >= 0, path);
  auto space = H5Dget_space(data);
  auto disk = H5Dget_type(data);
  hsize_t dims[3];
  Require(space >= 0 && H5Tequal(disk, type) > 0 &&
              H5Sget_simple_extent_ndims(space) == int(expected.size()) &&
              H5Sget_simple_extent_dims(space, dims, nullptr) > 0 &&
              std::equal(expected.begin(), expected.end(), dims) &&
              H5Tclose(disk) >= 0 && H5Sclose(space) >= 0,
          "invalid dataset " + path + "/" + name);
  return data;
}
void Read(hid_t data, hid_t type, void* buffer, hsize_t* origin, hsize_t* size,
          std::string const& path) {
  auto space = H5Dget_space(data);
  auto memory =
      H5Screate_simple(H5Sget_simple_extent_ndims(space), size, nullptr);
  Require(H5Sselect_hyperslab(space, H5S_SELECT_SET, origin, nullptr, size,
                              nullptr) >= 0 &&
              H5Dread(data, type, memory, space, H5P_DEFAULT, buffer) >= 0 &&
              H5Sclose(space) >= 0 && H5Sclose(memory) >= 0,
          "read failed " + path);
}
// Independent reads on a parallel handle. Split rows, not time, so even a
// one-frame volume is verified across ranks. Never gather historical fields.
void VerifyParts(Series& s, Prefix const& prefix, Count start,
                 std::uint64_t seal) {
  Count seen = 0;
  constexpr Count block = 32768;
  std::vector<Macro> buffer(std::min(s.rows, block));
  for (Count part = 0; part < prefix.parts; ++part) {
    std::ostringstream out;
    out << prefix.directory << "/" << s.name << "/samples_" << std::setfill('0')
        << std::setw(6) << part << ".h5";
    auto path = out.str();
    auto file = Open(path, s, prefix, false);
    Count n = Integer(file, "frame_count");
    Require(Integer(file, "part_index") == part && n > 0 &&
                n <= prefix.frames - seen,
            "invalid part " + path);
    auto steps = Dataset(file, "level_step", H5T_STD_I64LE, {hsize_t(n)}, path);
    auto times = Dataset(file, "time", H5T_IEEE_F64LE, {hsize_t(n)}, path);
    auto data = Dataset(file, "samples", H5T_IEEE_F64LE,
                        {hsize_t(n), hsize_t(s.rows), 4}, path);
    for (Count offset = block * mpi::MyProc(); offset < n;
         offset += block * mpi::NProcs()) {
      hsize_t pos = offset, len = std::min(block, n - offset);
      std::vector<Count> step(len);
      std::vector<double> time(len);
      Read(steps, H5T_NATIVE_INT64, step.data(), &pos, &len, path);
      Read(times, H5T_NATIVE_DOUBLE, time.data(), &pos, &len, path);
      for (Count i = 0; i < len; ++i) {
        Count expected = start + (seen + offset + i) * s.clock.interval;
        Require(step[i] == expected && time[i] == expected * s.dt,
                "invalid time axis " + path);
      }
    }
    Count per = s.rows / mpi::NProcs(), extra = s.rows % mpi::NProcs(),
          rank = mpi::MyProc();
    Count first = per * rank + std::min(extra, rank),
          end = first + per + (rank < extra);
    for (Count f = 0; f < n; ++f)
      for (Count row = first; row < end; row += block) {
        hsize_t origin[] = {hsize_t(f), hsize_t(row), 0},
                size[] = {1, hsize_t(std::min(block, end - row)), 4};
        Read(data, H5T_NATIVE_DOUBLE, buffer.data(), origin, size, path);
        s.Accumulate(buffer.data(), size[1], part, f, row);
      }
    if (prefix.seal != "legacy") {
      auto words = Text(file, "integrity");
      Require(words.size() == 16 * (s.spans.size() + 1),
              "invalid checksum metadata " + path);
      seal = fwh_integrity::Extend(seal, part, n, words);
      Require(Text(file, "prefix_seal") == fwh_integrity::Hex(seal),
              "volume seal mismatch " + path);
    }
    seen += n;
    Require(H5Dclose(steps) >= 0 && H5Dclose(times) >= 0 &&
                H5Dclose(data) >= 0 && H5Fclose(file) >= 0,
            path);
  }
  Require(prefix.seal == "legacy" || fwh_integrity::Hex(seal) == prefix.seal,
          "prefix checksum mismatch " + prefix.directory + "/" + s.name);
  Require(seen == prefix.frames, "missing frames " + prefix.directory);
}
// Check the physical reference even for an empty prefix, where there is
// no sample time axis to cross-check the geometry's time scale.
void CheckReference(hid_t file, char const* name, double const* expected,
                    int count, std::string const& path) {
  auto attr = H5Aopen(file, name, H5P_DEFAULT);
  auto space = H5Aget_space(attr);
  auto type = H5Aget_type(attr);
  std::array<double, 3> values{};
  Require(
      space >= 0 && H5Sget_simple_extent_ndims(space) == (count == 1 ? 0 : 1) &&
          H5Sget_simple_extent_npoints(space) == count &&
          H5Tequal(type, H5T_IEEE_F64LE) > 0 &&
          H5Aread(attr, H5T_NATIVE_DOUBLE, values.data()) >= 0 &&
          H5Tclose(type) >= 0 && H5Sclose(space) >= 0 && H5Aclose(attr) >= 0 &&
          std::equal(values.begin(), values.begin() + count, expected),
      "parent reference mismatch " + path + " attribute=" + name);
}
// Walk only links authorized by the checkpoint and the child geometries.
// A parent's own Complete can be absent or describe a longer branch.
void VerifyChain(Series& s, std::string const& names, Count old_end,
                 std::string const& previous, input::FwhOutput const& options,
                 double dt0, std::ostream* record) {
  auto current = s.parent;
  Count stop = s.restart;
  Count remaining = s.inherited;
  std::set<std::string> visited;
  std::uint64_t digest = 0;
  while (true) {
    Require(visited.insert(current.run).second, "cycle " + current.run);
    auto path = current.directory + "/" + s.name + "/geometry.h5";
    auto anchor = GeometryDigest(path);
    digest ^= anchor;
    auto file = Open(path, s, current, true);
    Require((H5Aexists(file, "integrity_version") > 0) ==
                    (current.seal != "legacy") &&
                (current.seal == "legacy" ||
                 Integer(file, "integrity_version") == 1),
            "invalid integrity version " + path);
    CheckReference(file, "dt0", &dt0, 1, path);
    CheckReference(file, "level_dt", &s.dt, 1, path);
    CheckReference(file, "reference_density", &*options.density, 1, path);
    CheckReference(file, "reference_velocity", options.velocity.data(), 3,
                   path);
    Count end = Integer(file, "end_step");
    if (end == -1)
      end = INT64_MAX;
    Require(Text(file, "surface_names") == names &&
                Text(file, "group_name") == s.name &&
                Integer(file, "surfel_count") == s.rows &&
                Integer(file, "start_step") == s.clock.start &&
                Integer(file, "interval_steps") == s.clock.interval &&
                end >= s.clock.start && end <= old_end &&
                (visited.size() != 1 || end == old_end),
            "incompatible geometry or clock " + path);
    Count restart = -1;
    if (H5Aexists(file, "restart_coarse_step") > 0) {
      restart = Integer(file, "restart_coarse_step");
      Require(restart >= 0 && restart <= stop &&
                  Integer(file, "sequence_first_step") == s.sequence,
              "wrong branch " + path);
    }
    auto start =
        restart < 0 ? s.clock.start : After(s.clock, restart << s.level);
    Count expected =
        Frames(start, std::min(end, stop << s.level), s.clock.interval);
    Require(current.frames == expected && current.parts >= 0 &&
                current.parts <= expected && expected <= remaining &&
                current.last ==
                    (expected ? start + (expected - 1) * s.clock.interval : -1),
            "prefix bounds " + path);
    remaining -= expected;
    Prefix parent;
    if (H5Aexists(file, "parent_run_id") > 0) {
      Require(restart >= 0 && Text(file, "parent_geometry_id") == s.geometry,
              "invalid parent " + path);
      if (current.seal != "legacy")
        parent.seal = Text(file, "parent_seal");
      parent.run = Text(file, "parent_run_id");
      parent.layout = Text(file, "parent_layout_id");
      parent.directory =
          Resolve(current.directory, Text(file, "parent_directory"));
      parent.parts = Integer(file, "parent_part_count");
      parent.frames = Integer(file, "parent_frame_count");
      parent.last = Integer(file, "parent_last_step");
    }
    Require(visited.size() != 1 || previous == parent.run,
            "wrong parent link " + path);
    Require(H5Fclose(file) >= 0, path);
    s.run = current.run;
    VerifyParts(s, current, start, anchor);
    if (record) {
      auto directory = fs::canonical(current.directory);
      auto child = fs::weakly_canonical(fs::absolute(options.directory));
      auto relative = child.lexically_relative(directory);
      if (!relative.empty() && *relative.begin() != "..")
        *record
            << "# FWH_WARNING nested_output group=" << s.name
            << " ancestor=" << directory
            << " keep child and parent together; prefer sibling directories\n";
      *record << "# FWH_AUTHORIZED group=" << s.name
              << " depth=" << visited.size() << " parent_run=" << current.run
              << " layout_id=" << current.layout << " seal=" << current.seal
              << " parts=" << current.parts << " frames=" << current.frames
              << " last_step=" << current.last << " stop_l0_step=" << stop
              << " directory=" << directory << " directory_source="
              << (visited.size() > 1                 ? "ancestor"
                  : options.parent_directory.empty() ? "checkpoint"
                                                     : "input")
              << "\n";
    }
    if (parent.run.empty()) {
      Require(s.sequence == start && !remaining, "missing ancestor " + path);
      break;
    }
    current = std::move(parent);
    stop = restart;
    old_end = end;
  }
  Require((digest ^ Combine(s.local_digest)) == s.history,
          "geometry or sample checksum mismatch in authorized prefix " +
              s.parent.directory + "/" + s.name);
  s.local_digest = 0;
}
} // namespace

// Include the absolute file position so reordering equal-sized slabs cannot
// preserve the checksum. The XOR reduction does not depend on ownership.
void Series::Accumulate(Macro const* data, Count n, Count part, Count frame,
                        Count row) {
  static_assert(sizeof(Macro) == 4 * sizeof(double));
  auto key = case_io::Digest(run.data(), run.size());
  Count indices[] = {part, frame};
  key = case_io::Digest(reinterpret_cast<char const*>(indices), sizeof(indices),
                        key);
  for (Count i = 0; i < n; ++i)
    local_digest ^= case_io::Digest(reinterpret_cast<char const*>(data + i),
                                    sizeof(Macro), key ^ (row + i));
}
void Series::CheckPrefix(int coarse_step) const {
  auto stop = std::min(clock.end, Count(coarse_step) << level);
  Require(total == Frames(begin, stop, clock.interval) &&
              total + inherited == Frames(sequence, stop, clock.interval) &&
              last == (total ? begin + (total - 1) * clock.interval : -1) &&
              !round && !buffered && !written,
          "incomplete prefix " + name);
}
// Resolve the scientific inputs before constructing any sampling routes.
// Only the checkpoint descriptor is authoritative, never the parent's tail.
void Output::Inherit(std::string const& record) {
  std::istringstream stream(record);
  std::string magic, directory, run;
  int step;
  std::size_t groups;
  double dt, density;
  std::array<double, 3> velocity;
  stream >> magic >> step >> groups >> run >> std::quoted(directory) >> dt >>
      density >> velocity[0] >> velocity[1] >> velocity[2];
  bool sealed = magic == "LBM3D_FWH_SEGMENTS_V3";
  Require(stream && (sealed || magic == "LBM3D_FWH_SEGMENTS_V2") &&
              step == m_restart && step >= 0 && groups && dt == m_dt &&
              !directory.empty(),
          "invalid FwhSegments header, step or dt");
  Require(!m_explicit ||
              (density == *m_options.density && velocity == m_options.velocity),
          "checkpoint references differ from fwh.reference_density or "
          "fwh.reference_velocity");
  m_options.density = density;
  m_options.velocity = velocity;
  ValidateReferences();
  if (!m_options.parent_directory.empty())
    directory = m_options.parent_directory;
  std::error_code error;
  auto resolved = fs::canonical(directory, error);
  Require(!error, "cannot resolve parent " + directory +
                      " (check fwh.parent_directory)");

  std::map<std::string, input::FwhGroup> overrides;
  for (auto const& item : m_options.groups)
    overrides.emplace(item.name, item);
  m_options.groups.clear();
  std::set<std::string> selected;
  auto valid_name = [](std::string const& value) {
    return !value.empty() && value.front() >= 'a' && value.front() <= 'z' &&
           value.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") ==
               std::string::npos;
  };
  for (std::size_t index = 0; index < groups; ++index) {
    std::string name;
    auto auth = std::make_unique<Authorization>();
    auto& a = *auth;
    auto& p = a.parent;
    p.run = run;
    p.directory = resolved.string();
    Count at, start, interval, first, cumulative_last;
    stream >> name >> a.level >> at >> a.geometry >> p.layout >>
        std::quoted(a.names) >> start >> interval >> a.end >> a.sequence >>
        p.parts >> p.frames >> first >> p.last >> a.inherited >>
        cumulative_last >> std::quoted(a.previous) >> a.history;
    if (sealed)
      stream >> p.seal;
    Require(stream && valid_name(name) && !m_authorized.count(name) &&
                a.level >= 0 && a.level <= 30 &&
                at == (Count(step) << a.level) && interval > 0 &&
                interval <= (Count(1) << 53) && start >= 0 &&
                start < (Count(1) << 53) && a.end >= start &&
                (a.end == INT64_MAX || a.end < (Count(1) << 53)) &&
                a.sequence >= start && a.sequence <= (Count(1) << 53) &&
                (a.sequence - start) % interval == 0 &&
                (!sealed || (p.seal.size() == 16 &&
                             p.seal.find_first_not_of("0123456789abcdef") ==
                                 std::string::npos)),
            "invalid FwhSegments group " + name);
    Count scale = Count(1) << a.level;
    Require(start % scale == 0 && (a.end == INT64_MAX || a.end % scale == 0),
            "non-L0 window in checkpoint group " + name);
    auto& spec = m_options.groups.emplace_back();
    if (auto it = overrides.find(name); it != overrides.end()) {
      spec = std::move(it->second);
      overrides.erase(it);
    } else {
      spec.name = name;
      spec.start_l0_step = -1;
    }
    auto mismatch = "incompatible group fwh.group." + name + ".";
    if (spec.surfaces.empty()) {
      std::istringstream list(a.names);
      for (std::string face; list >> face;)
        spec.surfaces.push_back(face);
    }
    Require(!spec.surfaces.empty() && Surfaces(spec) == a.names,
            mismatch + "surfaces (including order)");
    for (auto const& face : spec.surfaces)
      Require(valid_name(face) && selected.insert(face).second,
              mismatch + "surfaces " + face);
    Require(spec.start_l0_step < 0 || spec.start_l0_step == start / scale,
            mismatch + "start_l0_step");
    Require(!spec.interval_steps || spec.interval_steps == interval,
            mismatch + "interval");
    spec.start_l0_step = start / scale;
    spec.interval_steps = interval;
    if (spec.end_l0_step)
      Require(a.end != INT64_MAX && *spec.end_l0_step >= a.end / scale,
              mismatch + "end_l0_step cannot shorten window");
    else if (a.end != INT64_MAX)
      spec.end_l0_step = a.end / scale;

    // Count against the requested window so an extension cannot skip a
    // scheduled frame at or before the restart, including a sparse clock.
    Count stop = at;
    if (spec.end_l0_step && *spec.end_l0_step < step)
      stop = *spec.end_l0_step * scale;
    Count due = Frames(a.sequence, stop, interval);
    Require(
        p.frames >= 0 && p.frames <= due && p.parts >= 0 &&
            p.parts <= p.frames && (p.frames == 0) == (p.parts == 0) &&
            a.inherited == due &&
            cumulative_last == (due ? a.sequence + (due - 1) * interval : -1) &&
            p.last == (p.frames ? cumulative_last : -1) &&
            first ==
                (p.frames ? cumulative_last - (p.frames - 1) * interval : -1),
        "missing historical frames " + name);
    m_authorized.emplace(name, std::move(auth));
  }
  Require((stream >> std::ws).eof(), "trailing FwhSegments data");
  if (!overrides.empty())
    Require(false, "unauthorized fwh.group." + overrides.begin()->first);
  m_request.groups = m_options.groups;
}

void Output::Bind(Checkpoint& checkpoint) {
  m_restart = checkpoint.Restarting() ? checkpoint.Step() : -1;
  if (m_options.restart_mode == "continue")
    Inherit(checkpoint.AuthorizedSegments());
  m_saving = amrex::ParmParse("checkpoint").contains("prefix");
  checkpoint.BeforeSave([this](int step) { return Segments(step); });
}
void Output::Restore() {
  Require(m_authorized.empty() || m_series.size() == m_authorized.size(),
          "checkpoint group count differs");
  for (auto& [name, ptr] : m_series) {
    auto& s = *ptr;
    s.checkpointing = m_saving;
    s.restart = m_restart;
    Count step = s.restart < 0 ? -1 : s.restart << s.level;
    s.begin = After(s.clock, step);
    s.sequence = s.begin;
    if (m_authorized.empty())
      continue;
    auto it = m_authorized.find(name);
    Require(it != m_authorized.end(), "unauthorized group " + name);
    auto const& a = *it->second;
    Require(a.level == s.level && a.geometry == s.geometry,
            "incompatible group, geometry or clock " + name);
    s.parent = a.parent;
    s.sequence = a.sequence;
    s.inherited = a.inherited;
    s.history = a.history;
    std::ostringstream record;
    bool report = m_report && mpi::IOProcessor();
    VerifyChain(s, a.names, a.end, a.previous, m_options, m_dt,
                report ? &record : nullptr);
    if (report)
      m_report(record.str());
    auto& p = s.parent;
    p.directory =
        Hint(fs::weakly_canonical(fs::absolute(m_options.directory)).string(),
             p.directory);
    amrex::Print() << "FWH_RESTART group=" << name
                   << " authorized_parts=" << p.parts
                   << " cumulative_frames=" << s.inherited
                   << " next=" << s.begin << " source=checkpoint start_l0_step="
                   << (s.clock.start >> s.level)
                   << " interval=" << s.clock.interval << " end_l0_step="
                   << (s.clock.end == INT64_MAX
                           ? "unbounded"
                           : std::to_string(s.clock.end >> s.level))
                   << " surfaces=" << std::quoted(a.names)
                   << " parent_run=" << p.run << "\n";
  }
  m_authorized.clear();
}
std::string Output::Segments(int step) {
  auto const start = amrex::second();
  CheckStorage("checkpoint", step);
  Seal();
  std::ostringstream out;
  out << "LBM3D_FWH_SEGMENTS_V3 " << step << " " << m_series.size() << " "
      << m_run << " "
      << std::quoted(fs::canonical(m_options.directory).string()) << " "
      << std::setprecision(17) << m_dt << " " << *m_options.density;
  for (double v : m_options.velocity)
    out << " " << v;
  out << "\n";
  for (auto const& [name, ptr] : m_series) {
    auto& s = *ptr;
    s.CheckPrefix(step);
    auto spec =
        std::find_if(m_options.groups.begin(), m_options.groups.end(),
                     [&](auto const& item) { return item.name == name; });
    Count cumulative = s.inherited + s.total;
    out << name << " " << s.level << " " << (Count(step) << s.level) << " "
        << s.geometry << " " << s.layout << " " << std::quoted(Surfaces(*spec))
        << " " << s.clock.start << " " << s.clock.interval << " " << s.clock.end
        << " " << s.sequence << " " << s.parts << " " << s.total << " "
        << (s.total ? s.begin : -1) << " " << s.last << " " << cumulative << " "
        << (cumulative ? s.sequence + (cumulative - 1) * s.clock.interval : -1)
        << " " << std::quoted(s.parent.run) << " "
        << (s.history ^ Combine(s.local_digest)) << " "
        << fwh_integrity::Hex(s.seal) << "\n";
  }
  auto result = out.str();
  amrex::Print() << "FWH_CHECKPOINT step=" << step
                 << " io_rank_segments_s=" << amrex::second() - start << "\n";
  return result;
}
void Series::BindGeometry() {
  seal = GeometryDigest(directory + "/geometry.h5");
  if (checkpointing)
    history ^= seal;
}
} // namespace lbm3d::fwh
