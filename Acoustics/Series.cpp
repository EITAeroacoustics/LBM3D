#include <limits>
#include "Resources.H"
#include "../Source/CaseIO/FwhIntegrity.H"
#include <climits>
#include <iomanip>
#include <iostream>
#include <tuple>
#include <utility>
#include <type_traits>
#include <string_view>

namespace eit {
namespace {
std::string ReadText(fs::path const& path) {
  // Broadcast only small text metadata. All ranks must see the same
  // configuration before collective file operations.
  std::string contents;
  if (!rank) {
    std::ifstream stream(path);
    Require(stream.good(), "cannot read " + path.string());
    contents.assign(std::istreambuf_iterator<char>(stream), {});
    Require(!stream.bad() && contents.size() <= INT_MAX,
            "invalid text file " + path.string());
  }
  int length = contents.size();
  MPI_Bcast(&length, 1, MPI_INT, 0, MPI_COMM_WORLD);
  contents.resize(length);
  MPI_Bcast(contents.data(), length, MPI_CHAR, 0, MPI_COMM_WORLD);
  return contents;
}
std::string Trim(std::string const& text) {
  auto first = text.find_first_not_of(" \t\r");
  return first == std::string::npos
             ? std::string()
             : text.substr(first, text.find_last_not_of(" \t\r") - first + 1);
}
std::string_view NextLine(std::string_view& rest) {
  auto end = rest.find('\n');
  auto line = rest.substr(0, end);
  rest.remove_prefix(line.size() + (end != std::string_view::npos));
  return line;
}
// Preflight the file size on the reader before allocating or broadcasting it.
// Then bound the decoded table and uniqueness index before reserving rows.
std::string ObserverText(fs::path const& path, Job& job) {
  std::string text;
  Bytes stats[3]{};
  if (!rank) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    auto length = file.tellg();
    Require(file.good() && length >= 0, "cannot read " + path.string());
    Require(length <= INT_MAX,
            "observer.file exceeds MPI text size " + path.string());
    auto check = [&](Bytes bytes) {
      Require(!job.limit || bytes <= job.limit,
              "observer.file=" + path.string() +
                  " CSV estimate_bytes=" + std::to_string(bytes) +
                  " exceeds resources.max_memory_mib_per_rank limit_bytes=" +
                  std::to_string(job.limit));
    };
    stats[0] = Bytes(length);
    Bytes raw = stats[0] + 1 + sizeof(Index) * job.bins.capacity();
    check(raw);
    text.resize(stats[0]);
    file.seekg(0);
    Require(file.read(text.data(), length) &&
                file.peek() == std::char_traits<char>::eof() && !file.bad(),
            "cannot read stable observer.file " + path.string());
    Bytes longest = 0;
    std::string_view rest(text);
    while (!rest.empty()) {
      auto line = NextLine(rest);
      longest = std::max(longest, Bytes(line.size()));
      if (line.find_first_not_of(" \t\r") != std::string_view::npos)
        ++stats[1];
    }
    // Include header in the conservative reserve, one 64-byte ID plus
    // terminator and an estimated tree node per sorted string view.
    Require(stats[1] <= INT_MAX / 2, "too many observer rows " + path.string());
    stats[2] = raw +
               stats[1] * (sizeof(Point) + sizeof(int) + sizeof(std::string) +
                           65 + 64) +
               6 * longest;
    check(stats[2]);
  }
  Require(MPI_Bcast(stats, 3, MPI_UINT64_T, 0, MPI_COMM_WORLD) == MPI_SUCCESS,
          "observer size broadcast");
  text.resize(stats[0]);
  Require(MPI_Bcast(text.data(), int(stats[0]), MPI_CHAR, 0, MPI_COMM_WORLD) ==
              MPI_SUCCESS,
          "observer table broadcast");
  job.csv_peak = stats[2];
  job.observer_lines.reserve(stats[1]);
  job.observers.reserve(stats[1]);
  job.observer_ids.reserve(stats[1]);
  return text;
}
} // namespace

void ReadObservers(fs::path const& path, Job& job) {
  // Simple CSV with a fixed header. IDs are metadata; keep numeric HDF5
  // paths and the exact row order even when two sensors coincide.
  job.observer_file = path;
  auto text = ObserverText(path, job);
  std::string_view rest(text);
  // Reserved storage keeps the ID views stable for the whole parse.
  std::set<std::string_view> ids;
  bool header = false;
  Bytes number = 0;
  while (!rest.empty()) {
    std::string line(NextLine(rest));
    if (++number == 1 && line.compare(0, 3, "\xef\xbb\xbf") == 0)
      line.erase(0, 3);
    if (Trim(line).empty())
      continue;
    auto where = path.string() + ":" + std::to_string(number) + " ";
    std::array<std::string, 4> fields;
    std::size_t start = 0;
    for (std::size_t i = 0; i < fields.size(); ++i) {
      auto end = line.find(',', start);
      Require((end == std::string::npos) == (i == 3),
              where + "expected id,x,y,z");
      auto value = Trim(line.substr(start, end - start));
      if (value.size() >= 2 && value.front() == '"' && value.back() == '"')
        value = value.substr(1, value.size() - 2);
      fields[i] = value;
      if (i != 3)
        start = end + 1;
    }
    if (!header) {
      Require(fields == std::array<std::string, 4>{"id", "x", "y", "z"},
              where + "expected header id,x,y,z");
      header = true;
      continue;
    }
    auto const& id = fields[0];
    Require(!id.empty() && id.size() <= 64 &&
                id.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmno"
                                     "pqrstuvwxyz0123456789_.-") ==
                    std::string::npos,
            where + "invalid observer id " + id);
    job.observer_ids.push_back(id);
    Require(ids.insert(job.observer_ids.back()).second,
            where + "duplicate observer id " + id);
    Point point{};
    for (int axis = 0; axis < 3; ++axis) {
      auto const& token = fields[axis + 1];
      std::size_t parsed = 0;
      try {
        point[axis] = std::stod(token, &parsed);
      } catch (std::exception const&) {
        parsed = 0;
      }
      Require(parsed && parsed == token.size() && std::isfinite(point[axis]),
              where + "id=" + id +
                  " observer=" + std::to_string(job.observers.size()) +
                  " axis=" + std::string(1, "xyz"[axis]) +
                  " invalid coordinate " + token);
    }
    Require(job.observers.size() < INT_MAX / 2, where + "too many observers");
    job.observers.push_back(point);
    job.observer_lines.push_back(static_cast<int>(number));
  }
  Require(!job.observers.empty(),
          path.string() + " requires id,x,y,z and at least one observer");
}

namespace {
enum class FieldSource { Config, Manifest };
Fields ParseFields(fs::path const& path, FieldLines* lines,
                   FieldSource source) {
  std::istringstream input(ReadText(path));
  Fields fields;
  int line_number = 0;
  for (std::string line; std::getline(input, line);) {
    ++line_number;
    // Complete is writer-generated. A damaged suffix is never a user comment.
    if (source == FieldSource::Config) {
      line = Trim(line.substr(0, line.find('#')));
      if (line.empty())
        continue;
    } else if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    auto split = line.find('=');
    auto name = Trim(line.substr(0, split)),
         value = Trim(line.substr(split + 1));
    Require(split != std::string::npos && !name.empty() && !value.empty() &&
                (source == FieldSource::Config ||
                 (line == name + " = " + value &&
                  line.find('#') == std::string::npos)) &&
                fields.emplace(name, value).second,
            path.string() + ":" + std::to_string(line_number) +
                " invalid or duplicate field " + line);
    if (lines)
      lines->emplace(name, line_number);
  }
  Require(input.eof(), "incomplete " + path.string());
  return fields;
}
} // namespace
Fields Parse(fs::path const& path, FieldLines* lines) {
  return ParseFields(path, lines, FieldSource::Config);
}
namespace {
using Shape = std::vector<hsize_t>;
Shape Dimensions(hid_t space) {
  int size = H5Sget_simple_extent_ndims(space);
  Require(size >= 0 && size <= 3, "invalid array rank");
  Shape dims(size);
  Check(H5Sget_simple_extent_dims(space, dims.data(), nullptr));
  return dims;
}
// Resolve the owning file only on failure, outside the normal I/O path.
hid_t CheckField(hid_t id, hid_t object, char const* key) {
  if (id >= 0)
    return id;
  auto length = H5Fget_name(object, nullptr, 0);
  std::string path = "<unknown>";
  if (length > 0) {
    path.resize(length + 1);
    H5Fget_name(object, path.data(), path.size());
    path.resize(length);
  }
  throw std::runtime_error("cannot open " + path + " field=" + key);
}
std::string Text(hid_t object, char const* key) {
  Handle attr(CheckField(H5Aopen(object, key, H5P_DEFAULT), object, key),
              H5Aclose);
  Handle type(H5Aget_type(attr), H5Tclose), space(H5Aget_space(attr), H5Sclose);
  auto length = H5Tget_size(type);
  Require(Dimensions(space).empty() && H5Tget_class(type) == H5T_STRING &&
              H5Tis_variable_str(type) == 0 && length && length <= 1048576,
          key);
  std::string result(length, ' ');
  Check(H5Aread(attr, type, result.data()));
  Require(result.find('\0') == std::string::npos && result.back() != ' ', key);
  return result;
}
template <class T> T Number(hid_t object, char const* key) {
  Handle attr(CheckField(H5Aopen(object, key, H5P_DEFAULT), object, key),
              H5Aclose);
  Handle type(H5Aget_type(attr), H5Tclose), space(H5Aget_space(attr), H5Sclose);
  constexpr bool scalar = std::is_same_v<T, Index>;
  Require(Dimensions(space) ==
                  (std::is_same_v<T, Point>                   ? Shape{3}
                   : std::is_same_v<T, std::array<double, 2>> ? Shape{2}
                                                              : Shape{}) &&
              H5Tequal(type, scalar ? H5T_STD_I64LE : H5T_IEEE_F64LE) > 0,
          key);
  T value{};
  Check(H5Aread(attr, scalar ? H5T_NATIVE_INT64 : H5T_NATIVE_DOUBLE, &value));
  if constexpr (scalar)
    Require(value >= -1 && value <= (Index(1) << 53), key);
  else if constexpr (std::is_same_v<T, double>)
    Require(std::isfinite(value), key);
  else
    for (double component : value)
      Require(std::isfinite(component), key);
  return value;
}
Index Count(hid_t obj, char const* name) { return Number<Index>(obj, name); }
void Identity(hid_t file, Segment const& part, std::string const& kind) {
  Require(Text(file, "format") == "LBM3D_FWH_" + kind &&
              Count(file, "layout_version") == part.version &&
              Count(file, "level") == part.level &&
              Text(file, "components") == "rho ux uy uz" &&
              Text(file, "run_id") == part.run &&
              Text(file, "geometry_id") == part.geometry &&
              Text(file, "layout_id") == part.layout,
          "identity mismatch " + part.run);
}
using fwh_integrity::Word;
Word Combine(Word local) {
  Require(MPI_Allreduce(MPI_IN_PLACE, &local, 1, MPI_UINT64_T, MPI_BXOR,
                        MPI_COMM_WORLD) == MPI_SUCCESS,
          "checksum reduction");
  return local;
}
// Same fixed 1 MiB byte ranges as the checkpoint geometry fingerprint.
Word GeometryAnchor(fs::path const& path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  Index length = input.tellg();
  Require(length > 0, path.string());
  constexpr Index block = 1 << 20;
  std::vector<unsigned char> data(std::min(length, block));
  Word local = 0;
  for (Word offset = block * rank; offset < Word(length);
       offset += block * ranks) {
    Index n = std::min(block, length - Index(offset));
    input.seekg(offset);
    Require(bool(input.read(reinterpret_cast<char*>(data.data()), n)),
            path.string());
    Word hash = offset;
    for (Index j = 0; j < n; ++j)
      hash = (hash ^ data[j]) * 1099511628211ULL;
    local ^= hash;
  }
  return Combine(local);
}
Index LayerStep(Index coarse, int level) {
  Require(coarse >= 0 && coarse <= ((Index(1) << 53) >> level),
          "invalid coarse step");
  return coarse << level;
}
} // namespace
Sequence::Sequence(fs::path root, std::string const& group_name)
    : group(group_name) {
  auto const manifest = root / "Complete";
  FieldLines lines;
  auto fields = ParseFields(manifest, &lines, FieldSource::Manifest);
  auto field = [&](std::string const& name) -> std::string const& {
    auto it = fields.find(name);
    if (it == fields.end())
      throw std::runtime_error(manifest.string() + " missing " + name);
    return it->second;
  };
  auto integer = [&](std::string const& name) {
    auto const& value = field(name);
    try {
      return Integer(value);
    } catch (std::exception const&) {
      throw std::runtime_error(manifest.string() + ":" +
                               std::to_string(lines.at(name)) + " " + name +
                               " invalid integer " + value);
    }
  };
  auto groups = Words(field("group_names"));
  bool sealed = field("format") == "LBM3D_FWH_COMPLETE_V3";
  int version = sealed || field("format") == "LBM3D_FWH_COMPLETE_V2" ? 2 : 1;
  auto const& list = field("group_names");
  auto valid_name = [](std::string const& name) {
    return !name.empty() && name.front() >= 'a' && name.front() <= 'z' &&
           name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") ==
               std::string::npos;
  };
  Require(
      !groups.empty() && list.find_first_of("\t\r\v\f") == std::string::npos &&
          list.find("  ") == std::string::npos &&
          std::all_of(groups.begin(), groups.end(), valid_name) &&
          std::is_sorted(groups.begin(), groups.end()) &&
          std::adjacent_find(groups.begin(), groups.end()) == groups.end(),
      "invalid, duplicate or unordered group_names in " + manifest.string());
  if (group.empty()) {
    Require(groups.size() == 1,
            "specify input.group; available groups: " + field("group_names"));
    group = groups.front();
  }
  Require(!group.empty() &&
              (version == 2 || field("format") == "LBM3D_FWH_COMPLETE_V1") &&
              std::count(groups.begin(), groups.end(), group) == 1,
          "missing group or invalid manifest: input.group=" + group +
              " available groups: " + field("group_names"));
  auto key = [&](std::string const& name) { return field(group + "." + name); };
  Index level = integer(group + ".level");
  Require(level >= 0 && level <= 30, "invalid level");
  Segment part{root / group,     field("run_id"), key("geometry_id"),
               key("layout_id"), int(level),      version};
  if (sealed) {
    part.seal = key("seal");
    Require(part.seal != "legacy", "missing V3 leaf seal");
  }
  part.count = integer(group + ".frame_count");
  part.parts = integer(group + ".part_count");
  Index stop = LayerStep(integer("stop_coarse_step"), level);
  Index expected_last = integer(group + ".last_step"), origin = -1, end = -1;
  std::set<std::string> seen;
  while (true) {
    Require(seen.insert(part.run).second, "cyclic parent chain");
    if (part.seal != "legacy") {
      Require(part.seal.size() == 16 &&
                  part.seal.find_first_not_of("0123456789abcdef") ==
                      std::string::npos,
              "invalid seal " + part.run);
      part.anchor = GeometryAnchor(part.folder / "geometry.h5");
    }
    auto file = File(part.folder / "geometry.h5");
    Require(
        (H5Aexists(file, "integrity_version") > 0) == (part.seal != "legacy") &&
            (part.seal == "legacy" || Count(file, "integrity_version") == 1),
        "invalid integrity version " + part.run);
    Identity(file, part, "GEOMETRY");
    Require(Text(file, "group_name") == group &&
                Text(file, "units") == "dimensionless" &&
                Text(file, "association") == "surfel_centroid" &&
                Text(file, "frame") == "inertial" &&
                Text(file, "source") == "lbm3d",
            "invalid geometry header");
    auto current = Words(Text(file, "surface_names"));
    H5G_info_t surfaces{};
    Check(H5Gget_info_by_name(file, "surfaces", &surfaces, H5P_DEFAULT));
    Require(surfaces.nlinks == current.size(), "unexpected surface count");
    auto start = Count(file, "start_step"), limit = Count(file, "end_step"),
         step = Count(file, "interval_steps");
    auto rho = Number<double>(file, "reference_density"),
         c = Number<double>(file, "sound_speed"),
         delta = Number<double>(file, "level_dt");
    auto velocity = Number<Point>(file, "reference_velocity");
    Require(std::isfinite(delta) && start >= 0 &&
                (limit == -1 || limit >= start) && step > 0 && delta > 0 &&
                std::ldexp(delta, level) == Number<double>(file, "dt0"),
            "invalid clock group=" + group + " run=" + part.run);
    auto speed = std::hypot(velocity[0], velocity[1], velocity[2]);
    if (!(rho > 0 && std::abs(c - 1. / std::sqrt(3.)) < 1.e-15 && speed < c)) {
      std::ostringstream reason;
      reason << std::setprecision(17) << "invalid reference group=" << group
             << " run=" << part.run << " reference_density=" << rho
             << " reference_velocity magnitude=" << speed
             << " requires positive density and speed < sound_speed=" << c
             << " (expected 1/sqrt(3))";
      throw std::runtime_error(reason.str());
    }
    auto restart = H5Aexists(file, "restart_coarse_step") > 0
                       ? LayerStep(Count(file, "restart_coarse_step"), level)
                       : Index(-1);
    Require(restart <= stop, "restart after stop");
    part.start =
        start + (restart >= start ? ((restart - start) / step + 1) * step : 0);
    Require((H5Aexists(file, "sequence_first_step") > 0) == (restart >= 0),
            "invalid restart metadata");
    Index sequence = restart >= 0 ? Count(file, "sequence_first_step") : start;
    Require(sequence >= 0 && part.start <= (Index(1) << 53), "step overflow");
    if (chain.empty()) {
      names = current;
      origin = start;
      first = sequence;
      interval = step;
      density = rho;
      stream = velocity;
      sound = c;
      dt = delta;
      Require(integer(group + ".first_step") == (part.count ? part.start : -1),
              "invalid first frame " + manifest.string() + " " + group +
                  ".first_step");
    }
    Require(!names.empty() && names == current && sequence == first &&
                start == origin && step == interval && rho == density &&
                velocity == stream && c == sound && delta == dt &&
                (chain.empty() || (part.geometry == chain.front().geometry &&
                                   (end < 0 || (limit >= 0 && limit <= end)))),
            "incompatible ancestor");
    end = limit;
    Index cursor = 0;
    for (auto const& name : names) {
      Require(name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") ==
                  std::string::npos,
              "invalid surface name");
      Handle face(H5Gopen2(file, ("surfaces/" + name).c_str(), H5P_DEFAULT),
                  H5Gclose);
      Index count = Count(face, "surfel_count");
      if (chain.empty())
        spans.emplace(name, Span{cursor, count});
      Require(count > 0 && count <= (Index(1) << 53) - cursor &&
                  spans.at(name).count == count &&
                  spans.at(name).first == cursor &&
                  Count(face, "first_surfel") == cursor,
              "surface layout");
      cursor += count;
    }
    rows = Count(file, "surfel_count");
    Require(rows > 0 && rows == cursor, "invalid row coverage");
    if (end >= 0)
      stop = std::min(stop, end);
    Require(part.count ==
                    (stop < part.start ? 0 : 1 + (stop - part.start) / step) &&
                part.parts >= 0 && part.parts <= part.count &&
                bool(part.parts) == bool(part.count) &&
                expected_last ==
                    (part.count ? part.start + (part.count - 1) * step : -1),
            "unauthorized or missing frames group=" + group +
                " run=" + part.run + " directory=" + part.folder.string());
    chain.push_back(part);
    if (H5Aexists(file, "parent_run_id") <= 0) {
      Require(first == part.start, "wrong sequence origin");
      break;
    }
    // The child authorizes a prefix even if the parent never published
    // Complete.
    Require(restart >= 0, "parent without restart");
    stop = restart;
    expected_last = Count(file, "parent_last_step");
    root = root / Text(file, "parent_directory");
    part = {root / group,
            Text(file, "parent_run_id"),
            Text(file, "parent_geometry_id"),
            Text(file, "parent_layout_id"),
            int(level),
            version};
    if (chain.back().seal != "legacy")
      part.seal = Text(file, "parent_seal");
    part.count = Count(file, "parent_frame_count");
    part.parts = Count(file, "parent_part_count");
  }
  std::reverse(chain.begin(), chain.end());
  for (auto const& segment : chain) {
    if (segment.count)
      Require(total <= ((Index(1) << 53) - first) / interval &&
                  segment.start == first + total * interval,
              "gap in history");
    Require(segment.count <= (Index(1) << 53) + 1 - total,
            "frame count overflow");
    total += segment.count;
  }
  // A stopped run may have no scheduled frames. Verification still walks
  // each geometry and checks the authorized zero-volume seal below.
  Require(std::isfinite(interval * dt) &&
              (!total || std::isfinite((first + (total - 1) * interval) * dt)),
          "invalid time range");
}
namespace {
struct Data {
  Handle dataset, space;
  Shape shape;
  Data(hid_t file, char const* name, hid_t type)
      : dataset(CheckField(H5Dopen2(file, name, H5P_DEFAULT), file, name),
                H5Dclose),
        space(H5Dget_space(dataset), H5Sclose), shape(Dimensions(space)) {
    Handle stored(H5Dget_type(dataset), H5Tclose),
        props(H5Dget_create_plist(dataset), H5Pclose);
    Require(H5Tequal(stored, type) > 0 && H5Pget_nfilters(props) == 0, name);
  }
  void Read(Shape const& begin, Shape const& count, void* values) {
    Require(count.size() == shape.size() && begin.size() == shape.size(),
            "dimension mismatch");
    bool empty = false;
    for (std::size_t i = 0; i < count.size(); ++i) {
      Require(begin[i] <= shape[i] && count[i] <= shape[i] - begin[i],
              "invalid hyperslab");
      empty |= count[i] == 0;
    }
    Handle memory(H5Screate_simple(count.size(), count.data(), nullptr),
                  H5Sclose);
    if (empty) {
      Check(H5Sselect_none(space));
      Check(H5Sselect_none(memory));
    } else
      Check(H5Sselect_hyperslab(space, H5S_SELECT_SET, begin.data(), nullptr,
                                count.data(), nullptr));
    Handle type(H5Dget_type(dataset), H5Tclose);
    auto transfer = Transfer();
    Check(H5Dread(dataset, type, memory, space, transfer, values));
  }
};
template <class T>
std::vector<T> Rows(hid_t face, char const* name, hsize_t size, hsize_t first,
                    hsize_t count, int cols = 1) {
  Data data(face, name,
            std::is_same_v<T, double> ? H5T_IEEE_F64LE
            : std::is_same_v<T, int>  ? H5T_STD_I32LE
                                      : H5T_STD_I64LE);
  Shape shape{size}, start{first}, number{count};
  if (cols > 1) {
    shape.push_back(cols);
    start.push_back(0);
    number.push_back(cols);
  }
  Require(data.shape == shape &&
              count <=
                  std::numeric_limits<std::size_t>::max() / sizeof(T) / cols,
          name);
  std::vector<T> result(count * cols);
  data.Read(start, number, result.data());
  return result;
}
// One count exchange for a whole sparse permutation. Only the current
// round is materialized. Even empty ranks take part in every collective.
struct Traffic {
  Index bytes = 0, rounds = 0, peak = 0;
};

#ifdef LBM_FWH_SMALL_EXCHANGE
constexpr Index buffer_bytes = 8192;
#else
constexpr Index buffer_bytes = 8 * 1024 * 1024;
#endif

template <class T, class Make, class Consume>
void Exchange(std::vector<std::vector<T>> const& bins, Traffic& traffic,
              Make make, Consume consume) {
  using Wire = decltype(make(std::declval<T const&>()));
  static_assert(std::is_trivially_copyable_v<Wire>);
  constexpr Index stride = sizeof(Wire);
  constexpr Index limit = buffer_bytes / stride;
  static_assert(limit >= 2 && buffer_bytes <= INT_MAX);
  for (auto const& item : bins[rank])
    consume(make(item));
  if (ranks == 1)
    return;

  std::vector<Index> out(ranks), in(ranks);
  Index sent = 0, received = 0;
  for (int peer = 0; peer < ranks; ++peer)
    if (peer != rank) {
      out[peer] = bins[peer].size();
      sent += out[peer];
    }
  Require(MPI_Alltoall(out.data(), 1, MPI_INT64_T, in.data(), 1, MPI_INT64_T,
                       MPI_COMM_WORLD) == MPI_SUCCESS,
          "exchange counts");
  for (auto n : in)
    received += n;
  Index largest = std::max(sent, received);
  Require(MPI_Allreduce(MPI_IN_PLACE, &largest, 1, MPI_INT64_T, MPI_MAX,
                        MPI_COMM_WORLD) == MPI_SUCCESS,
          "exchange bound");
  if (!largest)
    return;
  traffic.bytes += sent * stride;
  // Reserve one rounding slot per peer. Slice each pair proportionally to
  // its actual count, so a hot pair can use the full budget. At extreme
  // rank counts use cyclic peer windows with matching source offsets.
  Index peers = largest <= limit ? ranks : std::min<Index>(ranks, limit / 2);
  Index rounds = largest <= limit ? 1 : 1 + (largest - 1) / (limit - peers);
  std::vector<int> sends(ranks), receives(ranks), from(ranks), to(ranks);
  std::vector<Wire> packed, incoming;
  packed.reserve(std::min(sent, limit));
  incoming.reserve(std::min(received, limit));
  for (Index window = 0; window < ranks; window += peers) {
    std::fill(sends.begin(), sends.end(), 0);
    std::fill(receives.begin(), receives.end(), 0);
    for (Index r = 0; r < rounds; ++r) {
      Index size = 0;
      packed.clear();
      auto cut = [&](Index n, Index i) {
        return n / rounds * i + std::min(n % rounds, i);
      };
      for (Index d = window; d < std::min<Index>(ranks, window + peers); ++d) {
        int dst = (rank + d) % ranks, src = (rank + Index(ranks) - d) % ranks;
        from[dst] = packed.size() * stride;
        Index first = cut(out[dst], r), last = cut(out[dst], r + 1);
        sends[dst] = (last - first) * stride;
        for (auto j = first; j < last; ++j)
          packed.push_back(make(bins[dst][j]));
        to[src] = size * stride;
        Index n = cut(in[src], r + 1) - cut(in[src], r);
        receives[src] = n * stride;
        size += n;
      }
      Require(packed.size() <= std::size_t(limit) && size <= limit,
              "exchange round overflow");
      incoming.resize(size);
      ++traffic.rounds;
      traffic.peak =
          std::max(traffic.peak, stride * std::max(Index(packed.size()), size));
      Require(MPI_Alltoallv(packed.data(), sends.data(), from.data(), MPI_BYTE,
                            incoming.data(), receives.data(), to.data(),
                            MPI_BYTE, MPI_COMM_WORLD) == MPI_SUCCESS,
              "record exchange");
      for (auto const& item : incoming)
        consume(item);
    }
  }
}

template <class T>
std::vector<T> Collect(std::vector<std::vector<T>>& bins, Traffic& traffic) {
  if (ranks == 1)
    return std::move(bins.front());
  std::vector<T> result;
  Exchange(
      bins, traffic, [](T const& item) { return item; },
      [&](T const& item) { result.push_back(item); });
  bins.clear();
  return result;
}
int Owner(Index id) {
  auto bits = static_cast<std::uint64_t>(id) * 11400714819323198485ULL;
  return (bits ^ (bits >> 32)) % ranks;
}
void Unique(std::vector<Index> const& ids, Traffic& traffic) {
  std::vector<std::vector<Index>> bins(ranks);
  for (auto id : ids) {
    Require(id >= 0, "negative ID");
    bins[Owner(id)].push_back(id);
  }
  auto received = Collect(bins, traffic);
  std::sort(received.begin(), received.end());
  Require(std::adjacent_find(received.begin(), received.end()) ==
              received.end(),
          "duplicate stable ID");
}
struct Edge {
  Index a, b;
};
// The declared closed surface uses snapped coordinates, not the request.
void CheckAnalytic(hid_t face, std::string const& name, std::string const& kind,
                   Job const& job) {
  auto const& observers = job.observers;
  Point lower{}, upper{}, center{};
  double radius = 0;
  std::size_t axis = 3;
  if (kind == "box") {
    lower = Number<Point>(face, "actual_lower");
    upper = Number<Point>(face, "actual_upper");
    for (int d = 0; d < 3; ++d)
      Require(lower[d] < upper[d], name + " invalid box bounds");
  } else {
    center = Number<Point>(face, "center");
    radius = Number<double>(face, "radius");
    Require(radius > 0, name + " invalid radius");
    if (kind == "cylinder") {
      auto label = Text(face, "axis");
      axis = std::string_view("xyz").find(label);
      auto caps = Number<std::array<double, 2>>(face, "actual_caps");
      Require(label.size() == 1 && axis < 3 && caps[0] < caps[1],
              name + " invalid cylinder axis or caps");
      lower[axis] = caps[0];
      upper[axis] = caps[1];
    }
  }
  for (std::size_t i = 0; i < observers.size(); ++i) {
    auto const& point = observers[i];
    double gap = -std::numeric_limits<double>::infinity(), scale = radius;
    Point relative{};
    for (int d = 0; d < 3; ++d) {
      if (kind == "box" || d == axis) {
        gap = std::max({gap, lower[d] - point[d], point[d] - upper[d]});
        scale = std::max({scale, std::abs(lower[d]), std::abs(upper[d])});
      } else {
        relative[d] = point[d] - center[d];
        scale = std::max(scale, std::abs(center[d]));
      }
    }
    if (kind != "box")
      gap = std::max(gap, std::hypot(relative[0], relative[1], relative[2]) -
                              radius);
    double tolerance = 32 * std::numeric_limits<double>::epsilon() * scale;
    if (!(gap > tolerance))
      throw std::runtime_error(Location(name, i, job) +
                               (gap < -tolerance
                                    ? " inside surface"
                                    : " on surface or numerically ambiguous") +
                               ", move observer outside " + kind);
  }
}

struct Mesh {
  Index links = 0;
  std::vector<double> faces;
  std::vector<Index> ids;
  Index first = 0;
};
struct Metrics;
struct History {
  std::vector<double> data;
  Index frames = 0;
  void Rebind(Mesh const&, Mesh const&, Metrics&);
};
struct Metrics {
  double geometry_seconds = 0, integral_seconds = 0, publish_seconds = 0,
         sample_seconds = 0;
  Index writes = 0;
  Traffic topology, identity, history;
  Index aligned = 0, reordered = 0, vertices = 0, runs = 0, point_reads = 0,
        sample_bytes = 0;
  double vertex_seconds = 0, rebind_seconds = 0;
};
Mesh Geometry(Segment const& segment, std::string const& name, Span span,
              Metrics& metrics, Job const* plan) {
  auto file = File(segment.folder / "geometry.h5");
  Handle face(H5Gopen2(file, ("surfaces/" + name).c_str(), H5P_DEFAULT),
              H5Gclose);
  auto split = [](hsize_t count, int peer) {
    return count / ranks * peer + std::min<hsize_t>(count % ranks, peer);
  };
  hsize_t size = span.count, first = split(size, rank),
          n = split(size, rank + 1) - first;
  Mesh mesh;
  mesh.first = span.first + first;

  if (plan)
    CheckGeometryBudget(name, *plan, n, 0);
  auto kind = Text(face, "type"), scale = Text(face, "cut_scale");
  Require((kind == "box" || kind == "sphere" || kind == "cylinder" ||
           kind == "implicit") &&
              (scale == "cell" || scale == "half_cell"),
          "invalid surface type or cutting scale");
  auto offsets = Rows<Index>(face, "offsets", size + 1, first, n + 1);
  Require(offsets.front() >= 0 && offsets.back() >= offsets.front(),
          "invalid offsets " + name);
  mesh.links = offsets.back() - offsets.front();
  if (plan)
    CheckGeometryBudget(name, *plan, n, mesh.links);
  auto centers = Rows<double>(face, "centroid", size, first, n, 3);
  std::vector<Winding> winding;
  if (plan && !plan->verify) {
    if (kind == "implicit")
      winding.resize(plan->observers.size());
    else {
      CheckAnalytic(face, name, kind, *plan);
      // The zero-frame delay calculation only needs centers. Execution
      // validates the full topology while streaming the segment.
      if (!plan->check) {
        mesh.faces.resize(7 * n);
        for (hsize_t i = 0; i < n; ++i)
          std::copy_n(centers.data() + 3 * i, 3, mesh.faces.data() + 7 * i);
        return mesh;
      }
    }
  }
  mesh.ids = Rows<Index>(face, "surfel_id", size, first, n);
  Unique(mesh.ids, metrics.topology);
  auto area = Rows<double>(face, "area", size, first, n);
  Data patches(face, "patch_id", H5T_STD_U8LE);
  Require(patches.shape == Shape{size}, "patch array");
  std::vector<unsigned char> patch(n);
  patches.Read({first}, {n}, patch.data());
  auto levels = Rows<int>(face, "level", size, first, n);
  // In V2 the group clock describes the slowest support. Each face may
  // contain owners from several levels on a common cutting lattice.
  auto cutting =
      segment.version == 2 ? Count(face, "cut_level") : segment.level;
  Require(cutting >= segment.level && cutting <= 30, "invalid cut_level");
  Data links(face, "connectivity", H5T_STD_I64LE),
      vertices(face, "vertices", H5T_IEEE_F64LE);
  Require(links.shape.size() == 1 && vertices.shape.size() == 2 &&
              vertices.shape[1] == 3 && offsets.front() >= 0 &&
              (first || offsets.front() == 0) &&
              (first + n != size || hsize_t(offsets.back()) == links.shape[0]),
          "invalid polygon layout");
  for (hsize_t i = 0; i < n; ++i)
    Require(offsets[i + 1] >= offsets[i] && offsets[i + 1] - offsets[i] >= 3,
            "invalid polygon offsets");
  hsize_t base = offsets.front(), length = offsets.back() - base;
  Require(base <= links.shape[0] && length <= links.shape[0] - base &&
              length <= INT64_MAX / 24 && vertices.shape[0] <= INT64_MAX / 24,
          "connectivity range");
  std::vector<Index> indices(length);
  links.Read({base}, {length}, indices.data());
  auto used = indices;
  std::sort(used.begin(), used.end());
  used.erase(std::unique(used.begin(), used.end()), used.end());
  auto vertex_count = vertices.shape[0],
       vertex_start = split(vertex_count, rank);
  Unique(Rows<Index>(face, "vertex_id", vertex_count, vertex_start,
                     split(vertex_count, rank + 1) - vertex_start),
         metrics.topology);
  // Only fetch coordinates referenced by this rank's polygons.
  auto const vertex_start_time = MPI_Wtime();
  std::size_t runs = 0;
  for (std::size_t i = 0; i < used.size(); ++i) {
    Require(used[i] >= 0 && hsize_t(used[i]) < vertex_count,
            "vertex out of range");
    runs += !i || used[i] != used[i - 1] + 1;
  }
  metrics.vertices += used.size();
  metrics.runs += runs;
  std::vector<double> xyz(used.size() * 3);
  {
    hsize_t values = xyz.size();
    Handle memory(H5Screate_simple(1, &values, nullptr), H5Sclose);
    Check(H5Sselect_none(vertices.space));
    // A long series of H5S_SELECT_OR calls is expensive for fragmented
    // selections. Use exact sorted ranges for compact runs, points otherwise.
    bool ranges = runs <= 256 && runs <= used.size() / 2;
#ifdef LBM_FWH_POINTS_ONLY
    ranges = false;
#endif
    if (!values)
      Check(H5Sselect_none(memory));
    else if (ranges) {
      for (std::size_t i = 0, j; i < used.size(); i = j) {
        j = i + 1;
        while (j < used.size() && used[j] == used[j - 1] + 1)
          ++j;
        hsize_t first_vertex[] = {hsize_t(used[i]), 0}, extent[] = {j - i, 3};
        Check(H5Sselect_hyperslab(vertices.space, H5S_SELECT_OR, first_vertex,
                                  nullptr, extent, nullptr));
      }
    } else {
      ++metrics.point_reads;
      Shape points;
      points.reserve(2 * values);
      for (auto id : used)
        for (int axis = 0; axis < 3; ++axis) {
          points.push_back(id);
          points.push_back(axis);
        }
      Check(H5Sselect_elements(vertices.space, H5S_SELECT_SET, values,
                               points.data()));
    }
    auto transfer = Transfer();
    Check(H5Dread(vertices.dataset, H5T_NATIVE_DOUBLE, memory, vertices.space,
                  transfer, xyz.data()));
  }
  metrics.vertex_seconds += MPI_Wtime() - vertex_start_time;
  // A receiver outside the global vertex/centroid box is exterior even
  // for a nonconvex surface. Only the remaining points need solid angles.
  std::vector<std::size_t> candidates;
  if (!winding.empty()) {
    std::array<double, 6> bounds;
    bounds.fill(-std::numeric_limits<double>::infinity());
    for (auto const* coordinates : {&xyz, &centers}) {
      for (std::size_t i = 0; i < coordinates->size(); ++i) {
        auto x = (*coordinates)[i];
        bounds[i % 3] = std::max(bounds[i % 3], -x);
        bounds[i % 3 + 3] = std::max(bounds[i % 3 + 3], x);
      }
    }
    Require(MPI_Allreduce(MPI_IN_PLACE, bounds.data(), 6, MPI_DOUBLE, MPI_MAX,
                          MPI_COMM_WORLD) == MPI_SUCCESS,
            "implicit bounds reduction");
    for (std::size_t k = 0; k < winding.size(); ++k) {
      auto const& point = plan->observers[k];
      bool outside = false;
      for (int d = 0; d < 3; ++d)
        outside |= point[d] < -bounds[d] || point[d] > bounds[d + 3];
      if (!outside)
        candidates.push_back(k);
    }
  }
  std::vector<std::vector<Edge>> edges(ranks);
  mesh.faces.reserve(n * 7);
  double orientation = 0;
  Point origin{};
  if (!rank)
    std::copy_n(centers.begin(), 3, origin.begin());
  MPI_Bcast(origin.data(), 3, MPI_DOUBLE, 0, MPI_COMM_WORLD);
  for (hsize_t i = 0; i < n; ++i) {
    Require(patch[i] <= (kind == "box"        ? 5
                         : kind == "cylinder" ? 2
                                              : 0) &&
                levels[i] >= segment.level && levels[i] <= cutting &&
                area[i] > 0 && std::isfinite(area[i]),
            "panel area or level");
    auto center = centers.data() + 3 * i;
    Point vector{};
    auto point = [&](Index vertex) {
      return xyz.data() +
             3 * (std::lower_bound(used.begin(), used.end(), vertex) -
                  used.begin());
    };
    for (Index j = offsets[i]; j < offsets[i + 1]; ++j) {
      Index a = indices[j - base],
            b = indices[(j + 1 == offsets[i + 1] ? offsets[i] : j + 1) - base];
      Require(a != b, "collapsed edge");
      edges[Owner(std::min(a, b))].push_back({a, b});
      auto left = point(a), right = point(b);
      for (auto k : candidates)
        winding[k].Add(plan->observers[k], center, left, right);
      for (int d = 0; d < 3; ++d) {
        int u = (d + 1) % 3, v = (d + 2) % 3;
        vector[d] += .5 * ((left[u] - center[u]) * (right[v] - center[v]) -
                           (left[v] - center[v]) * (right[u] - center[u]));
      }
    }
    double norm = std::hypot(vector[0], vector[1], vector[2]);
    Require(norm > 0 && std::abs(norm - area[i]) <= 4.e-13 + 1.e-10 * area[i],
            "area vector mismatch");
    mesh.faces.insert(mesh.faces.end(), center, center + 3);
    for (int d = 0; d < 3; ++d) {
      orientation += (center[d] - origin[d]) * vector[d];
      mesh.faces.push_back(vector[d] / norm);
    }
    mesh.faces.push_back(area[i]);
  }
  auto received = Collect(edges, metrics.topology);
  std::sort(received.begin(), received.end(), [](Edge a, Edge b) {
    return std::minmax(a.a, a.b) < std::minmax(b.a, b.b);
  });
  Require(received.size() % 2 == 0, "unpaired edges");
  for (std::size_t i = 0; i < received.size(); i += 2) {
    auto a = received[i], b = received[i + 1];
    Require(
        a.a == b.b && a.b == b.a &&
            (i == 0 || std::minmax(a.a, a.b) !=
                           std::minmax(received[i - 1].a, received[i - 1].b)),
        "non-manifold or unpaired edge");
  }
  MPI_Allreduce(MPI_IN_PLACE, &orientation, 1, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);
  Require(orientation > 0 && std::isfinite(orientation), "surface orientation");
  if (!candidates.empty())
    CheckWinding(name, *plan, winding);
  return mesh;
}
// Match only displaced IDs. Identical rows are checked even if a file
// advertises the previous layout ID. Never trust the metadata alone.
void History::Rebind(Mesh const& old, Mesh const& next, Metrics& metrics) {
  auto n = old.ids.size();
  Require(n == next.ids.size() && frames >= 0 && frames <= 4,
          "invalid history dimensions");
  using Face = std::array<double, 7>;
  auto check_face = [&](std::size_t row, double const* values) {
    Require(row < n &&
                std::equal(values, values + 7, next.faces.data() + 7 * row),
            "changed geometry or stable IDs");
  };
  int moved = 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (old.ids[i] == next.ids[i])
      check_face(i, old.faces.data() + 7 * i);
    else
      moved = 1;
  }
  Require(MPI_Allreduce(MPI_IN_PLACE, &moved, 1, MPI_INT, MPI_MAX,
                        MPI_COMM_WORLD) == MPI_SUCCESS,
          "row agreement");
  if (!moved) {
    ++metrics.aligned;
    return;
  }
  ++metrics.reordered;
  // Each hash owner pairs two compact addresses. Neither geometry nor
  // stencil history is replicated in this directory.
  struct Address {
    Index id, row;
    int owner;
  };
  struct Route {
    Index source, target;
    int destination;
  };
  struct Pair {
    Index source, target;
  };
  std::vector<std::vector<Pair>> rows(ranks);
  {
    std::vector<std::vector<Route>> routes(ranks);
    {
      std::vector<std::vector<Address>> bins(ranks);
      for (Index i = 0; i < Index(n); ++i) {
        auto a = old.ids[i], b = next.ids[i];
        if (a == b)
          continue;
        bins[Owner(a)].push_back({a, i, -1 - rank});
        bins[Owner(b)].push_back({b, i, rank});
      }
      auto joined = Collect(bins, metrics.identity);
      std::sort(joined.begin(), joined.end(), [](auto const& a, auto const& b) {
        return std::tie(a.id, a.owner) < std::tie(b.id, b.owner);
      });
      Require(joined.size() % 2 == 0, "different stable IDs");
      for (std::size_t i = 0; i < joined.size(); i += 2) {
        auto const& a = joined[i];
        auto const& b = joined[i + 1];
        Require(a.id == b.id && a.owner < 0 && b.owner >= 0,
                "changed geometry or stable IDs");
        routes[-1 - a.owner].push_back({a.row, b.row, b.owner});
      }
    }
    Exchange(
        routes, metrics.identity, [](Route const& r) { return r; },
        [&](Route const& r) {
          rows[r.destination].push_back({r.source, r.target});
        });
  }
  struct Panel {
    Index target;
    Face face;
  };
  Exchange(
      rows, metrics.identity,
      [&](Pair p) {
        Panel record{p.target, {}};
        std::copy_n(old.faces.data() + 7 * p.source, 7, record.face.begin());
        return record;
      },
      [&](Panel const& panel) { check_face(panel.target, panel.face.data()); });
  if (!frames)
    return;
  Require(data.size() == 4 * n * frames, "incomplete history");
  // Keep the original values intact until every permutation cycle is
  // complete. Only live frames cross the wire, directly to their final rank.
  std::vector<double> reordered(data);
  auto move_frames = [&](auto count) {
    constexpr int width = decltype(count)::value;
    struct Sample {
      Index target;
      std::array<double, 4 * width> value;
    };
    Exchange(
        rows, metrics.history,
        [&](Pair p) {
          Sample sample{p.target, {}};
          for (int t = 0; t < width; ++t)
            std::copy_n(data.data() + 4 * (t * n + p.source), 4,
                        sample.value.begin() + 4 * t);
          return sample;
        },
        [&](Sample const& sample) {
          for (int t = 0; t < width; ++t)
            std::copy_n(sample.value.begin() + 4 * t, 4,
                        reordered.data() + 4 * (t * n + sample.target));
        });
  };
  switch (frames) {
  case 1:
    move_frames(std::integral_constant<int, 1>{});
    break;
  case 2:
    move_frames(std::integral_constant<int, 2>{});
    break;
  case 3:
    move_frames(std::integral_constant<int, 3>{});
    break;
  case 4:
    move_frames(std::integral_constant<int, 4>{});
    break;
  }
  data.swap(reordered);
}
std::string CheckPart(hid_t file, Sequence const& series, Segment const& part,
                      Index index, Index seen, Index& frames) {
  Identity(file, part, "SAMPLES");
  H5G_info_t datasets{};
  Check(H5Gget_info_by_name(file, "/", &datasets, H5P_DEFAULT));
  Require(datasets.nlinks == 3, "unexpected sample datasets");
  frames = Count(file, "frame_count");
  Require(Count(file, "part_index") == index && frames > 0 &&
              frames <= part.count - seen,
          "invalid volume count or index");
  Require(frames <= INT64_MAX / 32 / series.rows, "volume byte count overflow");
  hsize_t rows = series.rows;
  Data values(file, "samples", H5T_IEEE_F64LE);
  Require(values.shape == Shape{hsize_t(frames), rows, 4},
          "invalid sample shape");
  Handle props(H5Dget_create_plist(values.dataset), H5Pclose);
  hsize_t chunk[3]{}, maximum[3]{};
  hsize_t blocks = (rows + 32767) / 32768;
  Require(H5Pget_chunk(props, 3, chunk) == 3 && chunk[0] == 1 &&
              chunk[1] == (rows + blocks - 1) / blocks && chunk[2] == 4 &&
              H5Sget_simple_extent_dims(values.space, nullptr, maximum) == 3 &&
              maximum[0] == H5S_UNLIMITED && maximum[1] == rows &&
              maximum[2] == 4,
          "invalid sample layout");
  Index first = frames / ranks * rank + std::min<Index>(rank, frames % ranks);
  Index n = frames / ranks + (rank < frames % ranks);
  // Open both axes once. All ranks issue the same collective reads, even
  // when the final round is empty locally. Checksums use volume offsets.
  Data steps(file, "level_step", H5T_STD_I64LE),
      times(file, "time", H5T_IEEE_F64LE);
  Require(steps.shape == Shape{hsize_t(frames)} && times.shape == steps.shape,
          "invalid time axis shape " + part.run +
              " volume=" + std::to_string(index));
  Index block = AxisRows(frames);
  std::vector<Index> step(std::min(n, block));
  std::vector<double> time(std::min(n, block));
  Word axis = 0;
  Index longest = frames / ranks + (frames % ranks != 0);
  for (Index offset = 0; offset < longest; offset += block) {
    Index begin = first + std::min(offset, n);
    Index count = std::min(block, std::max<Index>(0, n - offset));
    steps.Read({hsize_t(begin)}, {hsize_t(count)}, step.data());
    times.Read({hsize_t(begin)}, {hsize_t(count)}, time.data());
    for (Index i = 0; i < count; ++i) {
      auto row = begin + i;
      axis ^= fwh_integrity::Axis(row, step[i], time[i]);
      auto expected = part.start + (seen + row) * series.interval;
      if (step[i] != expected || time[i] != series.dt * expected)
        throw std::runtime_error("incorrect time axis " + part.run +
                                 " volume=" + std::to_string(index) +
                                 " frame=" + std::to_string(row));
    }
  }
  if (part.seal == "legacy")
    return {};
  auto words = Text(file, "integrity");
  Require(words.size() == 16 * (series.names.size() + 1) &&
              words.substr(0, 16) == fwh_integrity::Hex(Combine(axis)),
          "axis checksum mismatch " + part.run +
              " volume=" + std::to_string(index));
  return words;
}
} // namespace
void Process(Sequence const& series, std::string const& name, Job const& job,
             hid_t output, Budget& budget) {
  auto* plan = output < 0 ? &budget : nullptr;
  auto span = series.spans.at(name);
  auto stencil = Difference(job.scheme);
  bool spectral = !job.bins.empty();
  Index width = (job.verify || spectral) ? 0 : stencil.before + stencil.after;
  double dt = series.dt * series.interval;
  Metrics metrics;
  auto const start_time = MPI_Wtime();
  History history;
  Mesh mesh;
  std::vector<Receiver> observers;
  CheckGeometryBudget(name, job, 0, 0);
  if (!job.verify)
    observers.reserve(job.observers.size());
  Index processed = 0;
  Index batch = std::max<Index>(1, std::min(job.batch, series.total));
  for (auto const& part : series.chain) {
    if (&part != &series.chain.front()) {
      // Never carry an old input batch into the next geometry allocation.
      if (!history.frames)
        std::vector<double>().swap(history.data);
      else if (history.data.capacity() > 2 * history.data.size())
        std::vector<double>(history.data).swap(history.data);
    }
    auto geometry_start = MPI_Wtime();
    auto next = Geometry(part, name, span, metrics,
                         plan && observers.empty() ? &job : nullptr);
    metrics.geometry_seconds += MPI_Wtime() - geometry_start;
    if (&part != &series.chain.front()) {
      auto const start = MPI_Wtime();
      history.Rebind(mesh, next, metrics);
      metrics.rebind_seconds += MPI_Wtime() - start;
    }
    mesh = std::move(next);
    Index panels = mesh.faces.size() / 7;
    Require(panels <= INT_MAX / 32 / (batch + width),
            "surface=" + name +
                " local sample block too large, reduce input.batch_frames");
    if (!job.verify && observers.empty()) {
      // Negate minima to combine all receiver windows in one collective.
      // An empty rank contributes (-inf, 0) for each positive delay.
      Require(job.observers.size() <= INT_MAX / 2, "too many observers");
      std::vector<double> extrema(2 * job.observers.size());
      for (std::size_t i = 0; i < job.observers.size(); ++i) {
        auto bounds = extrema.data() + 2 * i;
        bounds[0] = std::numeric_limits<double>::infinity();
        if (Block(panels, 0, 0, series.total, dt, series.sound,
                  series.stream.data(), job.observers[i].data(),
                  mesh.faces.data(), nullptr, bounds, nullptr, job.scheme) != 0)
          throw std::runtime_error(Location(name, i, job) +
                                   " invalid distance or observer");
        bounds[0] = -bounds[0];
      }
      Require(MPI_Allreduce(MPI_IN_PLACE, extrema.data(),
                            static_cast<int>(extrema.size()), MPI_DOUBLE,
                            MPI_MAX, MPI_COMM_WORLD) == MPI_SUCCESS,
              "receiver delay reduction");
      for (auto position : job.observers) {
        auto index = observers.size();
        auto location = Location(name, index, job);
        Receiver receiver{};
        receiver.position = position;
        receiver.id = job.observer_ids[index];
        auto bounds = receiver.bounds;
        bounds[0] = -extrema[2 * index];
        bounds[1] = extrema[2 * index + 1];
        Require(std::isfinite(bounds[1] + (series.first + (series.total - 1) *
                                                              series.interval) *
                                              series.dt),
                location + " invalid receiver time");
        if (spectral) {
          if (!plan)
            receiver.pressure.resize(4 * job.bins.size());
          observers.push_back(std::move(receiver));
          continue;
        }
        double spread = std::ceil((bounds[1] - bounds[0]) / dt);
        Require(spread < series.total && spread + width < series.total,
                location + " insufficient frames: need " +
                    std::to_string(spread + width + 1) + ", got " +
                    std::to_string(series.total));
        receiver.first = stencil.before + Index(spread);
        receiver.last = series.total - stencil.after;
        auto path = name + "/" + std::to_string(observers.size());
        // Bound rounding in both index*dt and origin+index*dt by the
        // largest spacing in the nonnegative arrival window.
        double origin = series.first * series.dt + bounds[0];
        double last = origin + (receiver.last - 1) * dt;
        double spacing =
            std::nextafter(last, std::numeric_limits<double>::infinity()) -
            last;
        Require(std::isfinite(last) &&
                    (receiver.last - receiver.first == 1 || dt > 2 * spacing),
                "insufficient receiver time resolution " + location +
                    ", reduce observer distance or increase sample interval");
        if (!rank && plan)
          std::cout << path << " panels=" << span.count
                    << " frames=" << series.total
                    << " valid=" << receiver.last - receiver.first
                    << " delays=" << bounds[0] << " " << bounds[1] << "\n";
        if (!plan) {
          receiver.pressure.resize(2 * (batch + width + Index(spread) + 1));
          auto write_start = MPI_Wtime();
          Begin(output, path, receiver);
          metrics.publish_seconds += MPI_Wtime() - write_start;
        }
        observers.push_back(std::move(receiver));
      }
    }
    if (plan && &part == &series.chain.front()) {
      // A restart can change polygon order. Include the largest local
      // connectivity span across all segments without reading other rings.
      Index links = mesh.links;
      for (std::size_t k = 1; k < series.chain.size(); ++k) {
        auto file = File(series.chain[k].folder / "geometry.h5");
        Handle face(H5Gopen2(file, ("surfaces/" + name).c_str(), H5P_DEFAULT),
                    H5Gclose);
        auto first = mesh.first - span.first;
        auto lo = Rows<Index>(face, "offsets", span.count + 1, first, 1)[0];
        auto hi =
            Rows<Index>(face, "offsets", span.count + 1, first + panels, 1)[0];
        Require(lo >= 0 && hi >= lo, "invalid offsets " + name);
        links = std::max(links, hi - lo);
      }
      bool repeated =
          std::any_of(series.chain.begin(), series.chain.end(),
                      [batch](auto const& segment) {
                        return segment.parts > 1 || segment.count > batch;
                      });
      plan->Surface(name, job, panels, links, batch, width, series.total,
                    observers, repeated);
      if (!job.check)
        return;
    }
    // A new segment may reorder local rows even on the same MPI ranks.
    // Keep phases local to this segment and skip single-batch segments.
    auto cached = !plan && (part.parts > 1 || part.count > batch)
                      ? budget.cached_receivers.at(name)
                      : 0;
    std::size_t stride = cached ? panels * job.bins.size() : 0;
    std::vector<std::complex<double>> phases(stride * cached);
    bool initialize = true;
    Word seal = part.anchor;
    auto field = 1 + std::distance(series.names.begin(),
                                   std::find(series.names.begin(),
                                             series.names.end(), name));
    Index seen = 0;
    for (Index volume = 0; volume < part.parts; ++volume) {
      std::ostringstream filename;
      filename << "samples_" << std::setw(6) << std::setfill('0') << volume
               << ".h5";
      auto file = File(part.folder / filename.str());
      Index frames = 0;
      auto words = CheckPart(file, series, part, volume, seen, frames);
      if (!words.empty()) {
        seal = fwh_integrity::Extend(seal, volume, frames, words);
        Require(Text(file, "prefix_seal") == fwh_integrity::Hex(seal),
                "geometry or volume seal mismatch " + part.run + "/" +
                    series.group + "/" + filename.str());
      }
      Word local = 0;
      if (!job.check || job.verify) {
        Data samples(file, "samples", H5T_IEEE_F64LE);
        for (Index start = 0; start < frames; start += batch) {
          Index incoming = std::min(batch, frames - start),
                available = history.frames + incoming;
          auto& values = history.data;
          // Bound growth by the planned batch plus history even when
          // a small first volume is followed by a longer one.
          if (values.capacity() < std::size_t(4 * panels * available))
            values.reserve(4 * panels * (batch + width));
          values.resize(4 * panels * available);
          auto destination =
              panels ? values.data() + 4 * panels * history.frames : nullptr;
          metrics.sample_bytes += incoming * panels * 32;
          auto read_start = MPI_Wtime();
          samples.Read({hsize_t(start), hsize_t(mesh.first), 0},
                       {hsize_t(incoming), hsize_t(panels), 4}, destination);
          metrics.sample_seconds += MPI_Wtime() - read_start;
          for (Index i = 0; i < incoming * panels * 4; ++i)
            if (!std::isfinite(destination[i]) ||
                (i % 4 == 0 && destination[i] <= 0))
              throw std::runtime_error(
                  "nonphysical sample in " +
                  (part.folder / filename.str()).string() + " run=" + part.run +
                  " frame=" + std::to_string(start + i / 4 / panels) +
                  " row=" + std::to_string(mesh.first + i / 4 % panels) +
                  " component=" + std::to_string(i % 4));
          if (!words.empty())
            for (Index f = 0; f < incoming; ++f)
              for (Index j = 0; j < panels; ++j) {
                auto row = destination + 4 * (f * panels + j);
                local ^= fwh_integrity::Row(start + f, mesh.first + j, row[0],
                                            row[1], row[2], row[3]);
              }
          if (job.verify)
            continue;
          // Checksum raw samples first. Only new rows are converted;
          // rebind already checks unchanged geometry and transports the
          // previous four-component source rows in their new ID order.
          auto prepare_start = MPI_Wtime();
          PrepareSources(panels, incoming, series.density, series.stream.data(),
                         mesh.faces.data(), destination);
          metrics.integral_seconds += MPI_Wtime() - prepare_start;
          if (spectral) {
            auto integral_start = MPI_Wtime();
            for (std::size_t i = 0; i < observers.size(); ++i) {
              auto& receiver = observers[i];
              Spectrum(panels, incoming, processed, series.total, dt,
                       series.sound, series.stream.data(),
                       receiver.position.data(), mesh.faces.data(),
                       values.data(), job.bins, receiver.pressure.data(),
                       i < cached ? phases.data() + stride * i : nullptr,
                       initialize);
            }
            initialize = false;
            metrics.integral_seconds += MPI_Wtime() - integral_start;
            processed += incoming;
            continue;
          }
          // In the local time window, the first new derivative is at 'before'.
          // Future emissions cannot reach earlier than the next derivative.
          auto advance = std::max<Index>(0, available - width);
          Index base = processed - history.frames;
          if (advance)
            for (std::size_t i = 0; i < observers.size(); ++i) {
              auto& receiver = observers[i];
              auto& buffer = receiver.pressure;
              auto integral_start = MPI_Wtime();
              if (Block(panels, available, 0, buffer.size() / 2, dt,
                        series.sound, series.stream.data(),
                        receiver.position.data(), mesh.faces.data(),
                        values.data(), receiver.bounds, buffer.data(),
                        job.scheme) != 0)
                throw std::runtime_error(
                    Location(name, i, job) +
                    " integration failed, sample=" + std::to_string(processed));
              metrics.integral_seconds += MPI_Wtime() - integral_start;
              Index begin = std::max(receiver.first, base + stencil.before);
              Index end = base + stencil.before + advance;
              if (begin < end) {
                auto write_start = MPI_Wtime();
                Write(output, name + "/" + std::to_string(i), i % ranks,
                      begin - receiver.first, end - begin,
                      series.first * series.dt + receiver.bounds[0], begin, dt,
                      buffer.data() + 2 * (begin - base));
                metrics.publish_seconds += MPI_Wtime() - write_start;
                metrics.writes += 4;
              }
              std::move(buffer.begin() + 2 * advance, buffer.end(),
                        buffer.begin());
              std::fill(buffer.end() - 2 * advance, buffer.end(), 0.);
            }
          if (advance && panels)
            std::move(values.begin() + 4 * panels * advance, values.end(),
                      values.begin());
          history.frames = available - advance;
          values.resize(4 * panels * history.frames);
          processed += incoming;
        }
      }
      if (!words.empty() && (!job.check || job.verify))
        Require(words.substr(16 * field, 16) ==
                    fwh_integrity::Hex(Combine(local)),
                "sample checksum mismatch " + part.run + "/" + name + " " +
                    filename.str());
      seen += frames;
    }
    Require(part.seal == "legacy" || part.seal == fwh_integrity::Hex(seal),
            "segment seal mismatch " + part.run + "/" + series.group);
    Require(seen == part.count, "missing frames in " + part.run);
  }
  Require(job.check || processed == series.total, "incomplete sequence");
  if (spectral && !job.check) {
    auto write_start = MPI_Wtime();
    for (std::size_t i = 0; i < observers.size(); ++i)
      PublishSpectrum(output, name + "/" + std::to_string(i), observers[i],
                      i % ranks, job, 1. / (series.total * dt));
    metrics.publish_seconds += MPI_Wtime() - write_start;
    metrics.writes += 8 * observers.size();
  }
  Index totals[] = {metrics.topology.bytes,
                    metrics.identity.bytes,
                    metrics.history.bytes,
                    metrics.vertices,
                    metrics.runs,
                    metrics.point_reads,
                    metrics.sample_bytes,
                    Index(std::llround(metrics.integral_seconds * 1.e6)),
                    Index(std::llround(metrics.publish_seconds * 1.e6))};
  Index peak = std::max(
      {metrics.topology.peak, metrics.identity.peak, metrics.history.peak});
  double times[] = {metrics.vertex_seconds,   metrics.rebind_seconds,
                    MPI_Wtime() - start_time, double(peak),
                    metrics.geometry_seconds, metrics.sample_seconds,
                    metrics.integral_seconds, metrics.publish_seconds,
                    double(mesh.ids.size()),  double(metrics.sample_bytes)};
  // Piggyback microsecond sums on the existing counter reduction.
  Require(MPI_Reduce(rank ? totals : MPI_IN_PLACE, totals, 9, MPI_INT64_T,
                     MPI_SUM, 0, MPI_COMM_WORLD) == MPI_SUCCESS &&
              MPI_Reduce(rank ? times : MPI_IN_PLACE, times, 10, MPI_DOUBLE,
                         MPI_MAX, 0, MPI_COMM_WORLD) == MPI_SUCCESS,
          "post statistics");
  if (!rank)
    std::cout << "EITFWH_SCALE surface=" << name
              << " aligned=" << metrics.aligned
              << " reordered=" << metrics.reordered
              << " topology_bytes=" << totals[0]
              << " identity_bytes=" << totals[1]
              << " history_bytes=" << totals[2]
              << " topology_rounds=" << metrics.topology.rounds
              << " identity_rounds=" << metrics.identity.rounds
              << " history_rounds=" << metrics.history.rounds
              << " max_round_bytes=" << Index(times[3])
              << " vertices=" << totals[3] << " runs=" << totals[4]
              << " point_reads=" << totals[5] << " sample_bytes=" << totals[6]
              << " vertex_s=" << times[0] << " rebind_s=" << times[1]
              << " geometry_s=" << times[4] << " sample_read_s=" << times[5]
              << " integral_s=" << times[6] << " output_s=" << times[7]
              << " mean_integral_s=" << totals[7] * 1.e-6 / ranks
              << " mean_output_s=" << totals[8] * 1.e-6 / ranks
              << " max_panels=" << Index(times[8])
              << " max_sample_bytes=" << Index(times[9])
              << " h5_writes=" << metrics.writes << " process_s=" << times[2]
              << "\n";
}
} // namespace eit
