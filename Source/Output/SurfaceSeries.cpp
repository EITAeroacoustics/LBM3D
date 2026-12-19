#include <set>
#include <limits>
#include "SurfaceSeries.H"
#include "ParallelSeries.H"
#include <BlockArchive.H>
#include <iomanip>
#include <cmath>
#include <charconv>
#include <sstream>
#include <filesystem>
#include <cstring>
#include <sys/stat.h>
#include <unistd.h>

namespace lbm3d::surface {
namespace {
using namespace series;
namespace pd = amrex::ParallelDescriptor;
using I = std::int64_t;
using U = std::uint64_t;
namespace fs = std::filesystem;
using SurfaceList = std::vector<QuadSurface>;
std::string Base(QuadSurface const& b) { return "/Surfaces/" + b.name; }
std::string FrameKey(I i) {
  // Nonnegative archive rows use at least eight decimal digits.
  char digits[std::numeric_limits<I>::digits10 + 1];
  auto const end = std::to_chars(std::begin(digits), std::end(digits), i).ptr;
  std::string key = "/Fields/";
  if (end - digits < 8)
    key.append(8 - (end - digits), '0');
  return key.append(digits, end);
}
int Start(I n, int rank = pd::MyProc()) { return n * rank / pd::NProcs(); }
int Count(I n) { return Start(n, pd::MyProc() + 1) - Start(n); }

hid_t OpenGroup(hid_t f, std::string const& name, bool create = false) {
  if (create)
    Group(f, name);
  auto g = H5Gopen2(f, name.c_str(), H5P_DEFAULT);
  Check(g >= 0, name);
  return g;
}
void EndGroup(hid_t g) { Check(H5Gclose(g) >= 0, "close group"); }

template <class T> T Get(hid_t g, std::string const& name) {
  auto a = H5Aopen(g, name.c_str(), H5P_DEFAULT);
  Check(a >= 0, name);
  auto s = H5Aget_space(a), t = H5Aget_type(a);
  T value{};
  Check(H5Sget_simple_extent_type(s) == H5S_SCALAR, name);
  if constexpr (std::is_same_v<T, std::string>) {
    char* p = nullptr;
    Check(H5Tis_variable_str(t) > 0 && H5Tget_cset(t) == H5T_CSET_UTF8 &&
              H5Aread(a, t, &p) >= 0 && p,
          name);
    value = p;
    Check(H5free_memory(p) >= 0, name);
  } else
    Check(H5Tequal(t, Type<T>()) > 0 && H5Aread(a, t, &value) >= 0, name);
  Check(H5Tclose(t) >= 0 && H5Sclose(s) >= 0 && H5Aclose(a) >= 0, name);
  return value;
}

// Keep variable-length UTF-8 attributes outside parallel HDF5 transfers.
std::string MotionKey(Motion const& m) {
  std::string key = "rotation " + m.region;
  for (double v : {m.origin[0], m.origin[1], m.origin[2], m.axis[0], m.axis[1],
                   m.axis[2], m.omega, m.initial, m.reference}) {
    Check(std::isfinite(v), "nonfinite rotation");
    U bits;
    std::memcpy(&bits, &v, sizeof(bits));
    for (int i = 0; i < 8; ++i)
      key.push_back(char((bits >> (8 * i)) & 255));
  }
  return key;
}
void Triple(hid_t g, char const* key, Point const& value, bool read) {
  hsize_t n = 3;
  if (read) {
    auto a = H5Aopen(g, key, H5P_DEFAULT);
    Check(a >= 0, key);
    auto t = H5Aget_type(a), space = H5Aget_space(a);
    Point x;
    Check(t >= 0 && H5Tequal(t, H5T_IEEE_F64LE) > 0 && space >= 0 &&
              H5Sget_simple_extent_ndims(space) == 1 &&
              H5Sget_simple_extent_npoints(space) == 3 &&
              H5Aread(a, H5T_NATIVE_DOUBLE, x.data()) >= 0 && x == value,
          key);
    Check(H5Tclose(t) >= 0 && H5Sclose(space) >= 0 && H5Aclose(a) >= 0, key);
  } else {
    auto space = H5Screate_simple(1, &n, nullptr);
    auto a =
        H5Acreate2(g, key, H5T_IEEE_F64LE, space, H5P_DEFAULT, H5P_DEFAULT);
    Check(a >= 0 && H5Awrite(a, H5T_NATIVE_DOUBLE, value.data()) >= 0 &&
              H5Aclose(a) >= 0 && H5Sclose(space) >= 0,
          key);
  }
}
char const* Profile(SurfaceList const& list) {
  if (list.front().motion.region != "fixed")
    return "P5_ROWS_1";
  return std::any_of(list.begin(), list.end(),
                     [](auto const& s) { return bool(s.polygons); })
             ? "P4_ROWS_2"
             : "P3_ROWS_1";
}
bool Schema(std::string const& path, SurfaceList const& boxes,
            SamplingWindow window, I prefix, bool read, U signature,
            double dt) {
  int sealed = 1;
  if (pd::IOProcessor()) {
    auto status = fs::symlink_status(path);
    Check(read ? fs::is_regular_file(status) : !fs::exists(status), path);
    auto f =
        read ? H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT)
             : H5Fcreate(path.c_str(), H5F_ACC_EXCL, H5P_DEFAULT, H5P_DEFAULT);
    Check(f >= 0, path);
    auto text = [&](hid_t g, std::string const& key, std::string const& value) {
      if (read)
        Check(Get<std::string>(g, key) == value, path + " " + key);
      else
        Text(g, key, value);
    };
    auto number = [&](hid_t g, std::string const& key, auto value) {
      if (read)
        Check(Get<decltype(value)>(g, key) == value, path + " " + key);
      else
        Attribute(g, key, value);
    };
    if (read) {
      for (auto key : {"/Metadata", "/Regions", "/Time", "/Surfaces"})
        CheckLinks(f, key);
      H5G_info_t info{};
      Check(H5Gget_info_by_name(f, "/Surfaces", &info, H5P_DEFAULT) >= 0 &&
                info.nlinks == boxes.size(),
            path + " surface set");
    }
    auto m = OpenGroup(f, "/Metadata", !read);
    text(m, "format", "EXAFLOW_FWH_V1");
    if (read) {
      auto present = H5Aexists(m, "integrity");
      Check(present >= 0, path + " integrity");
      sealed = present > 0;
      if (!sealed)
        Check(H5Aexists(m, "sampling_signature") == 0 &&
                  H5Aexists(m, "time_step") == 0 &&
                  H5Aexists(m, "surface_count") == 0,
              path + " missing integrity");
    }
    if (sealed) {
      text(m, "integrity", Profile(boxes));
      number(m, "sampling_signature", signature);
      number(m, "time_step", dt);
      number(m, "surface_count", I(boxes.size()));
    }
    // Producer version is provenance. The format and field meanings govern
    // compatibility.
    if (read) {
      auto producer = Get<std::string>(m, "solver_version");
      Check(producer.find_first_not_of(" \t\r\n") != std::string::npos,
            path + " solver_version");
    } else
      Text(m, "solver_version", "exaflow-" LBM_VERSION);
    text(m, "units", "dimensionless");
    text(m, "geometry_frame", "inertial_zero_phase");
    text(m, "velocity_frame", "inertial_absolute");
    text(m, "pressure_definition", "p-p0");
    text(m, "stress", "pressure_only");
    number(m, "reference_density", 1.);
    number(m, "reference_pressure", 1. / 3);
    number(m, "pressure_density_factor", 1. / 3);
    number(m, "sound_speed", std::sqrt(1. / 3));
    number(m, "interval_steps", I(window.interval));
    number(m, "start_step", I(window.begin));
    if (read) {
      auto complete = Get<I>(m, "complete");
      Check(complete == 0 || complete == 1, path + " complete must be 0 or 1");
      auto committed = Get<I>(m, "committed_count");
      auto end = Get<I>(m, "end_step");
      // An interrupted batch may have advanced end_step before committing its
      // count.
      Check(prefix > 0 && committed >= prefix &&
                committed <= window.Through(window.end),
            path + " committed_count");
      Check(end >= window.Step(committed - 1) && end <= window.end &&
                window.Due(static_cast<int>(end)) &&
                (!complete || end == window.Step(committed - 1)),
            path + " end_step");
    } else {
      for (auto key : {"committed_count", "end_step", "complete"})
        Attribute(m, key, I(0));
      for (auto key : {"/Regions", "/Time", "/Surfaces"})
        Group(f, key);
    }
    EndGroup(m);
    std::set<std::string> regions;
    for (auto const& b : boxes) {
      auto const& rot = b.motion;
      if (!regions.insert(rot.region).second)
        continue;
      auto base = "/Regions/" + rot.region;
      if (read)
        CheckLinks(f, rot.Path());
      else
        Group(f, base);
      auto motion = OpenGroup(f, rot.Path(), !read);
      if (rot.region == "fixed")
        text(motion, "motion_type", "fixed");
      else {
        text(motion, "motion_type", "uniform_rotation");
        Triple(motion, "rotation_origin", rot.origin, read);
        Triple(motion, "rotation_axis", rot.axis, read);
        number(motion, "angular_velocity", rot.omega);
        number(motion, "initial_angle", rot.initial);
        number(motion, "reference_time", rot.reference);
      }
      EndGroup(motion);
    }
    if (read) {
      H5G_info_t info{};
      Check(H5Gget_info_by_name(f, "/Regions", &info, H5P_DEFAULT) >= 0 &&
                info.nlinks == regions.size(),
            path + " region set");
    }
    for (auto const& box : boxes) {
      if (read)
        CheckLinks(f, Base(box) + "/Motion");
      auto g = OpenGroup(f, Base(box), !read);
      text(g, "surface_id", box.name);
      if (box.polygons)
        Check(sealed, path + " missing solid integrity");
      text(g, "surface_type", box.polygons ? "solid" : "permeable");
      text(g, "body_id", box.polygons ? box.polygons->body : "");
      text(g, "region_id", box.motion.region);
      text(g, "normal_convention", "outward");
      number(g, "ordering_version", I(box.polygons ? 2 : 1));
      if (!read) {
        Check(H5Lcreate_hard(f, box.motion.Path().c_str(), g, "Motion",
                             H5P_DEFAULT, H5P_DEFAULT) >= 0,
              box.name);
        Group(g, "Geometry");
        Group(g, "Fields");
      } else {
        H5O_info_t a{}, b{};
        Check(H5Oget_info_by_name(f, box.motion.Path().c_str(), &a,
                                  H5O_INFO_BASIC, H5P_DEFAULT) >= 0 &&
                  H5Oget_info_by_name(g, "Motion", &b, H5O_INFO_BASIC,
                                      H5P_DEFAULT) >= 0 &&
                  std::memcmp(&a.token, &b.token, sizeof(a.token)) == 0,
              box.name + " motion");
      }
      EndGroup(g);
    }
    Check(H5Fclose(f) >= 0, path);
  }
  BL_MPI_REQUIRE(MPI_Bcast(&sealed, 1, MPI_INT, pd::IOProcessorNumber(),
                           pd::Communicator()));
  return sealed;
}

U Digest(std::string const& s);
U Global(U local);
// Hash the same logical row on every partition, then mix before XOR reduction.
// The legacy checkpoint digest below remains byte-compatible.
U Mix(U x) {
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}
U Append(U seed, U word) {
  for (int i = 0; i < 8; ++i) {
    seed = (seed ^ (word & 255)) * 1099511628211ULL;
    word >>= 8;
  }
  return seed;
}
U Bits(double value) {
  U word;
  std::memcpy(&word, &value, sizeof(word));
  return word;
}
void Seal(File const& f, std::string const& key, U value, bool read) {
  auto group = OpenGroup(f.Id(), key);
  if (read)
    Check(Get<U>(group, "checksum") == value, key + " checksum mismatch");
  else
    Attribute(group, "checksum", value);
  EndGroup(group);
}

void CheckLegacyGroup(File const& f, std::string const& key) {
  auto group = OpenGroup(f.Id(), key);
  Check(H5Aexists(group, "checksum") == 0,
        key + " missing integrity declaration");
  EndGroup(group);
}

// Geometry is deterministic across decompositions. Compare the authorized
// parent against regenerated rows before creating any output.
U GeometryRows(File const& f, QuadSurface const& b, bool read, U context,
               bool sealed) {
  U sum = 0;
  auto base = Base(b) + "/Geometry/";
  auto write = [&](std::string field, I total, int width, int scale,
                   auto generate, int offset = -1, int length = -1) {
    using T = decltype(generate(0, 0));
    int start = offset < 0 ? Start(total) : offset,
        n = length < 0 ? Count(total) : length;
    std::vector<T> values(n * width * scale);
    for (int i = 0; i < n; ++i)
      for (int c = 0; c < width * scale; ++c)
        values[i * width * scale + c] = generate(i + start, c);
    auto ref = read ? values : std::vector<T>{};
    f.Rows(base + field, total * scale, start * scale, n * scale, width,
           values.data(), read);
    if (read)
      Check(ref == values, base + field + " parent geometry mismatch");
    U seed = Digest(base + field);
    for (int i = 0; i < n; ++i) {
      U hash = seed + start + i;
      for (int c = 0; c < width * scale; ++c) {
        U word;
        std::memcpy(&word, &values[i * width * scale + c], sizeof(word));
        hash = Append(hash, word);
      }
      sum ^= Mix(hash);
    }
  };
  if (b.polygons) {
    auto const& p = *b.polygons;
    I begin = p.first_node + 2 * Start(b.panels);
    write(
        "coordinates", b.nodes, 3, 1,
        [&](int i, int c) { return p.points[i - p.first_node][c]; },
        p.first_node, p.points.size());
    write(
        "connectivity", b.nodes + 2 * b.panels, 1, 1,
        [&](int i, int) { return p.connectivity[i - begin]; }, begin,
        p.connectivity.size());
    int first = Start(b.panels);
    write("surfel_cell", b.panels, 3, 1,
          [&](int i, int c) { return p.cells[i - first][c]; });
    write("subcell_id", b.panels, 1, 1,
          [&](int i, int) { return p.subcells[i - first]; });
    context ^= Digest("solid " + p.body);
    if (b.motion.region != "fixed")
      context ^= Digest(MotionKey(b.motion));
  } else {
    write("coordinates", b.nodes, 3, 1,
          [&](int i, int c) { return b.node(i)[c]; });
    write("connectivity", b.panels, 1, 6, [&](int i, int c) -> I {
      return c < 2 ? 3 + c : b.panel(i).nodes[c - 2];
    });
  }
  write("surfel_id", b.panels, 1, 1, [](int i, int) { return U(i); });
  write("area", b.panels, 1, 1, [&](int i, int) { return b.panel(i).area; });
  write("normal", b.panels, 3, 1,
        [&](int i, int c) { return b.panel(i).normal[c]; });
  write("centroid", b.panels, 3, 1,
        [&](int i, int c) { return b.panel(i).center[c]; });
  U seal = 0;
  if (sealed) {
    seal = Global(sum) ^ context;
    Seal(f, Base(b) + "/Geometry", seal, read);
  } else
    CheckLegacyGroup(f, Base(b) + "/Geometry");
  return seal;
}

void Publish(std::string const& path, SurfaceList const& boxes, I count,
             SamplingWindow window, double dt, U signature) {
  auto target = path + ".xdmf";
  bool published = true;
  if (pd::IOProcessor()) {
    auto name = fs::path(path).filename().string() + ".h5:";
    StagedTextFile file;
    Check(file.Create(target + ".tmp"), target);
    auto& out = file.Stream();
    out << std::setprecision(17) << R"(<Xdmf Version="3.0"><Domain>)";
    auto info = [&](std::string key, std::string value) {
      out << "<Information Name=\"" << key << "\" Value=\"" << value
          << "\"/>\n";
    };
    info("Format", "EXAFLOW_FWH_V1");
    info("Integrity", Profile(boxes));
    info("SamplingSignature", std::to_string(signature));
    info("Metadata", name + "/Metadata");
    info("TimeIndex", name + "/Time");
    info("GeometryFrame", "inertial_zero_phase");
    info("VelocityFrame", "inertial_absolute");
    info("CommittedCount", std::to_string(count));
    out << R"(<Grid Name="FWH" GridType="Collection" CollectionType="Temporal">)";
    for (I r = 0; r < count; ++r) {
      out << "<Grid Name=\"frame_" << r
          << "\" GridType=\"Collection\" CollectionType=\"Spatial\"><Time "
             "Value=\""
          << window.Step(r) * dt << "\"/>\n";
      for (auto const& b : boxes) {
        auto base = name + Base(b);
        out << "<Grid Name=\"" << b.name << "\" GridType=\"Uniform\">\n";
        info("Surface", base);
        info("SurfaceType", b.polygons ? "solid" : "permeable");
        info("BodyId", b.polygons ? b.polygons->body : "");
        info("RegionId", b.motion.region);
        info("Motion", name + b.motion.Path());
        auto item = [&](std::string key, I n, bool vector, bool integer,
                        bool field = false) {
          out << "<DataItem Dimensions=\"" << n << (vector ? " 3" : "")
              << "\" Format=\"HDF\" NumberType=\""
              << (integer ? "Int" : "Float") << "\" Precision=\"8\">" << base
              << (field ? FrameKey(r) : "/Geometry") << "/" << key
              << "</DataItem>";
        };
        out << "<Topology TopologyType=\"Mixed\" NumberOfElements=\""
            << b.panels << "\">";
        item("connectivity", b.polygons ? b.nodes + 2 * b.panels : 6 * b.panels,
             false, true);
        out << "</Topology><Geometry GeometryType=\"XYZ\">";
        item("coordinates", b.nodes, true, false);
        out << "</Geometry>\n";
        for (std::string key :
             {"surfel_id", "centroid", "normal", "area", "density", "velocity",
              "pressure_fluctuation"}) {
          bool vector =
              key == "centroid" || key == "normal" || key == "velocity";
          out << "<Attribute Name=\"" << key << "\" AttributeType=\""
              << (vector ? "Vector" : "Scalar") << "\" Center=\"Cell\">";
          item(key, b.panels, vector, key == "surfel_id",
               key == "density" || key == "velocity" ||
                   key == "pressure_fluctuation");
          out << "</Attribute>\n";
        }
        out << "</Grid>\n";
      }
      out << "</Grid>\n";
    }
    out << "</Grid></Domain></Xdmf>\n";
    published = file.Finish(target);
  }
  Agree(published, "publish " + target);
}

U Digest(std::string const& s) { return case_io::Digest(s.data(), s.size()); }
U Global(U local) {
  U result = 0;
  BL_MPI_REQUIRE(MPI_Allreduce(&local, &result, 1, MPI_UINT64_T, MPI_BXOR,
                               pd::Communicator()));
  return result;
}

// A private sibling of the destination. Publication is a no-replace link
// only after global authorization and collective close have both succeeded.
class HistoryStage {
  std::string directory, file;
  struct stat identity{};
  bool Owns() const noexcept {
    struct stat current{};
    return !file.empty() && ::lstat(file.c_str(), &current) == 0 &&
           current.st_dev == identity.st_dev &&
           current.st_ino == identity.st_ino;
  }

public:
  void Discard() noexcept {
    if (Owns())
      ::unlink(file.c_str());
    if (!directory.empty())
      ::rmdir(directory.c_str());
  }
  ~HistoryStage() {
    if (pd::IOProcessor())
      Discard();
  }
  std::string const& Begin(std::string const& target) {
    directory =
        (fs::path(target).parent_path() / ".fwh-history-XXXXXX").string();
    if (pd::IOProcessor() && !::mkdtemp(directory.data())) {
      directory.clear();
      Fail("cannot stage " + target, pd::MyProc());
    }
    pd::Bcast(directory.data(), int(directory.size()), pd::IOProcessorNumber());
    file = directory + "/prefix.h5";
    return file;
  }
  void Claim() {
    if (pd::IOProcessor())
      Check(::lstat(file.c_str(), &identity) == 0 &&
                S_ISREG(identity.st_mode) && identity.st_nlink == 1,
            file);
    BL_MPI_REQUIRE(MPI_Bcast(&identity, sizeof(identity), MPI_BYTE,
                             pd::IOProcessorNumber(), pd::Communicator()));
  }
  void Commit(std::string const& target) {
    bool ok = true;
    if (pd::IOProcessor()) {
      ok = Owns() && ::link(file.c_str(), target.c_str()) == 0;
      Discard();
    }
    Agree(ok, "cannot publish authorized history " + target);
    file.clear();
    directory.clear();
  }
};

struct TransferDigest {
  U content = 0;
  double seconds = 0;
};
bool Physical(Values const& v) {
  return v[0] > 0 &&
         std::all_of(v.begin(), v.end(),
                     [](double a) { return std::isfinite(a); }) &&
         std::abs(v[4] - (v[0] - 1.) / 3.) <=
             32 * std::numeric_limits<double>::epsilon() *
                 std::max(1., std::abs(v[4]));
}
// Per-row contributions use global indices, never MPI ranks or local offsets.
U Fields(File const& f, QuadSurface const& b, I row,
         std::vector<Values>& values, std::vector<double>& tmp, bool read,
         U& mixed, TransferDigest* history = nullptr) {
  auto key = Base(b) + FrameKey(row);
  if (!read)
    Group(f.Id(), key);
  int start = Start(b.panels), n = Count(b.panels);
  if (tmp.size() < 3 * std::size_t(n))
    tmp.resize(3 * std::size_t(n));
  auto transfer = [&](std::string const& name, int component, int width) {
    if (!read)
      for (int i = 0; i < n; ++i)
        for (int c = 0; c < width; ++c)
          tmp[width * i + c] = values[i][component + c];
    f.Rows(key + "/" + name, b.panels, start, n, width, tmp.data(), read);
    if (read)
      for (int i = 0; i < n; ++i)
        for (int c = 0; c < width; ++c)
          values[i][component + c] = tmp[width * i + c];
  };
  transfer("density", 0, 1);
  transfer("velocity", 1, 3);
  transfer("pressure_fluctuation", 4, 1);
  double begin = history ? MPI_Wtime() : 0;
  if (history && !read) {
    // The same host values and global row identities were just verified.
    Seal(f, key, history->content, false);
    history->seconds += MPI_Wtime() - begin;
    return 0;
  }
  U sum = 0, seed = Digest(key);
  mixed = 0;
  for (int i = 0; i < n; ++i) {
    auto const& v = values[i];
    U hash = seed + start + i;
    for (double value : v)
      hash = Append(hash, Bits(value));
    sum ^= hash;
    mixed ^= Mix(hash);
  }
  if (history)
    history->seconds += MPI_Wtime() - begin;
  return sum;
}

class Series final : public Receiver {
  std::string path, parent;
  SamplingWindow window;
  int initial;
  int last_flush = -1;
  double data_flush = 0., marker_flush = 0., close_time = 0.;
  double write_seconds = 0, flush_seconds = 0, payload_seconds = 0;
  double dt;
  SurfaceList boxes;
  SaveRecord save_record;
  I prefix = 0, segments = 0, count = 0;
  U signature = 0, authorized = 0, local = 0;
  bool created = false, published = false;
  File out;
  HistoryStage stage;
  bool prepared = false;
  static constexpr I block = 256;
  struct stat identity{};
  void VerifyName(bool claim = false) {
    struct stat current{};
    Agree(!pd::IOProcessor() ||
              (::lstat((path + ".h5").c_str(), &current) == 0 &&
               S_ISREG(current.st_mode) && current.st_nlink == 1 &&
               (claim || (identity.st_dev == current.st_dev &&
                          identity.st_ino == current.st_ino))),
          path + " changed during publication");
    if (claim)
      identity = current;
  }
  std::size_t batch = 1;
  using FrameData = std::vector<std::vector<Values>>;
  // Only the active prefix can be committed. Lazily reuse slots across
  // partial checkpoint flushes. The sampler may overwrite views on return.
  std::vector<FrameData> frames;
  std::size_t pending = 0;
  std::vector<double> components;

  U Context() const {
    U h = Append(signature, Bits(dt));
    return Append(Append(Append(h, window.begin), window.interval),
                  boxes.size());
  }
  U Stamp(I row, bool start) const {
    I step = window.Step(row);
    return Append(Append(Append(Context(), step), Bits(step * dt)), start);
  }
  void WriteClock(I first, I n) {
    std::array<I, block> steps;
    std::array<double, block> times;
    for (I i = 0; i < n; ++i) {
      steps[i] = window.Step(first + i);
      times[i] = steps[i] * dt;
    }
    out.WriteAxisBlock("/Time/step", first, n, steps.data());
    out.WriteAxisBlock("/Time/time", first, n, times.data());
  }
  void CommitCount(I frames) {
    double started = MPI_Wtime();
    out.Flush();
    double split = MPI_Wtime();
    data_flush += split - started;
    auto m = OpenGroup(out.Id(), "/Metadata");
    Attribute(m, "end_step", window.Step(frames - 1), true);
    Attribute(m, "committed_count", frames, true);
    EndGroup(m);
    out.Flush();
    double end = MPI_Wtime();
    marker_flush += end - split;
    flush_seconds += end - started;
  }
  void CloseCommitted() {
    double started = MPI_Wtime();
    // CommitCount already flushed data and the committed prefix.
    out.CloseFlushed();
    auto elapsed = MPI_Wtime() - started;
    close_time += elapsed;
    flush_seconds += elapsed;
  }
  // Bind each geometry seal exactly once to the authorized history, including
  // envelopes in a mixed series. Pure P3 keeps its original checkpoint format.
  U Geometry(File const& file, bool read, bool sealed) {
    U seed = 0;
    bool solid = false;
    for (auto const& b : boxes) {
      solid |= bool(b.polygons);
      seed = Append(seed, GeometryRows(file, b, read, Context(), sealed));
    }
    return solid && pd::IOProcessor() ? seed : 0;
  }
  void Restore(bool copy) {
    double begin = MPI_Wtime(), write = 0;
    Phase phase([this] { stage.Discard(); });
    bool sealed = Schema(parent, boxes, window, prefix, true, signature, dt);
    File src;
    src.Read(parent);
    U hash = Geometry(src, true, sealed);
    if (copy) {
      auto start = MPI_Wtime();
      auto const& temp = stage.Begin(path);
      Schema(temp, boxes, window, 0, false, signature, dt);
      stage.Claim();
      out.Append(temp);
      for (auto const& b : boxes)
        GeometryRows(out, b, false, Context(), true);
      write += MPI_Wtime() - start;
    }
    std::array<I, block> boundaries, steps;
    std::array<double, block> times;
    I k = 0, loaded = 0, previous = -1;
    U bytes = 0;
    TransferDigest digest;
    std::vector<Values> data;
    for (I first = 0; first < prefix; first += block) {
      I n = std::min(block, prefix - first);
      src.ReadAxisBlock("/Time/step", first, n, steps.data());
      src.ReadAxisBlock("/Time/time", first, n, times.data());
      for (I i = 0; i < n; ++i)
        Check(steps[i] == window.Step(first + i) && times[i] == steps[i] * dt,
              "invalid surface_sampling clock row " +
                  std::to_string(first + i));
      if (copy) {
        auto start = MPI_Wtime();
        out.WriteAxisBlock("/Time/step", first, n, steps.data());
        out.WriteAxisBlock("/Time/time", first, n, times.data());
        write += MPI_Wtime() - start;
      }
      for (I r = first; r < first + n; ++r) {
        if (k == loaded && k < segments) {
          I size = std::min(block, segments - k);
          src.ReadAxisBlock("/Time/segment_start", k, size, boundaries.data());
          for (I j = 0; j < size; ++j) {
            auto row = boundaries[j];
            Check(row > previous && row < prefix && (k + j || row == 0),
                  "invalid parent segments");
            if (pd::IOProcessor())
              hash ^= Digest("segment " + std::to_string(k + j) + " " +
                             std::to_string(row));
            previous = row;
          }
          if (copy) {
            auto start = MPI_Wtime();
            out.WriteAxisBlock("/Time/segment_start", k, size,
                               boundaries.data());
            write += MPI_Wtime() - start;
          }
          loaded += size;
        }
        bool start = k < segments && r == boundaries[k % block];
        if (start)
          ++k;
        U stamp = Stamp(r, start);
        for (auto const& b : boxes) {
          data.resize(Count(b.panels));
          U mixed;
          hash ^= Fields(src, b, r, data, components, true, mixed, &digest);
          double const verify = MPI_Wtime();
          auto const key = Base(b) + FrameKey(r);
          digest.content = Global(mixed) ^ stamp;
          if (sealed)
            Seal(src, key, digest.content, true);
          else
            CheckLegacyGroup(src, key);
          Agree(std::all_of(data.begin(), data.end(), Physical),
                key + " invalid density, velocity or pressure relation");
          digest.seconds += MPI_Wtime() - verify;
          if (copy) {
            auto now = MPI_Wtime();
            Fields(out, b, r, data, components, false, mixed, &digest);
            write += MPI_Wtime() - now;
          }
          bytes += panel_bytes * b.panels;
        }
      }
    }
    Check(k == segments, "invalid parent segments");
    src.End();
    Check(Global(hash) == authorized,
          "surface_sampling authorized prefix checksum mismatch: " + parent);
    if (copy)
      local = hash;
    // Keep the verified file private and open. The first new batch (or a
    // history-only flush) commits and closes it before linking the target.
    double elapsed = MPI_Wtime() - begin;
    double values[] = {elapsed, elapsed - write, write, phase.agreements,
                       digest.seconds};
    BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, values, 5, MPI_DOUBLE, MPI_MAX,
                                 pd::Communicator()));
    amrex::Print() << (copy ? "FWH_RESTORE" : "FWH_VALIDATE")
                   << " frames=" << prefix << " payload_bytes=" << bytes
                   << " seconds=" << values[0]
                   << " restore_seconds_max=" << values[0]
                   << " validate_seconds_max=" << values[1]
                   << " copy_seconds_max=" << values[2]

                   << " agree_seconds_max=" << values[3]
                   << " integrity_seconds_max=" << values[4] << "\n";
  }
  void Write(bool transfer_only = false) {
    if (pending == 0 && !transfer_only)
      return;
    if (created)
      VerifyName();
    double started = MPI_Wtime();
    Check(pending == 0 || frames[pending - 1].size() == boxes.size(),
          "incomplete sampling frame");
    // Publish a new rotor archive only after the first committed batch.
    bool staged =
        !created && (prefix || boxes.front().motion.region != "fixed");
    Phase phase([this] { stage.Discard(); });
    if (!created) {
      if (!prefix) {
        auto target = staged ? stage.Begin(path) : path + ".h5";
        Schema(target, boxes, window, 0, false, signature, dt);
        if (staged)
          stage.Claim();
        else
          VerifyName(true);
        out.Append(target);
        local = Geometry(out, false, true);
      }
      count = prefix;
    } else if (!out.Active())
      out.Append(path + ".h5");
    if (count == prefix && pending != 0) {
      out.WriteAxis("/Time/segment_start", segments, count);
      if (pd::IOProcessor())
        local ^= Digest("segment " + std::to_string(segments) + " " +
                        std::to_string(count));
      ++segments;
    }
    if (pending != 0)
      WriteClock(count, I(pending));
    // Each row keeps its own XOR. Reduce in bounded blocks before publishing
    // the committed count, including partial batches at checkpoints.
    std::array<U, block> mixed;
    int used = 0;
    I row = count;
    std::size_t surface = 0;
    auto seal_rows = [&] {
      BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, mixed.data(), used,
                                   MPI_UINT64_T, MPI_BXOR, pd::Communicator()));
      for (int i = 0; i < used; ++i) {
        Seal(out, Base(boxes[surface]) + FrameKey(row),
             mixed[i] ^ Stamp(row, row == prefix), false);
        if (++surface == boxes.size()) {
          surface = 0;
          ++row;
        }
      }
      used = 0;
    };
    for (std::size_t slot = 0; slot < pending; ++slot) {
      auto& frame = frames[slot];
      for (std::size_t i = 0; i < boxes.size(); ++i) {
        local ^= Fields(out, boxes[i], count, frame[i], components, false,
                        mixed[used++]);
        if (used == block)
          seal_rows();
      }
      ++count;
    }
    if (used)
      seal_rows();
    payload_seconds += MPI_Wtime() - started;
    CommitCount(count);
    if (staged) {
      CloseCommitted();
      stage.Commit(path + ".h5");
      VerifyName(true);
    }
    created = true;
    pending = 0;
    write_seconds += MPI_Wtime() - started;
  }

public:
  Series(std::string output, SamplingWindow schedule, double delta,
         SurfaceList surfaces, int start, bool restart,
         std::string const& record, SaveRecord save)
      : path(std::move(output)), window(schedule), initial(start), dt(delta),
        boxes(std::move(surfaces)), save_record(std::move(save)) {
    Check(window.interval > 0 && !boxes.empty(),
          "surface_sampling configuration");
    std::ostringstream config;
    config << std::setprecision(17) << window.interval << " " << window.begin
           << " " << window.end << " " << dt;
    U bytes = 0;
    for (auto const& b : boxes) {
      Check(b.panels > 0 && b.panels <= INT_MAX / 32 && b.nodes > 0 &&
                b.nodes <= INT_MAX / 3 && b.panel && (b.node || b.polygons),
            "invalid surface geometry " + b.name);
      config << " " << b.name << " " << b.panels;
      for (int a = 0; a < 3; ++a)
        config << " " << b.lower[a] << " " << b.upper[a] << " "
               << b.divisions[a];
      // Identical counts no longer imply identical panel boundaries.
      if (!b.polygons)
        config << " box-grid-aligned-v1 " << b.region_binding;
      else
        config << " solid-visible-cell-v2 " << b.polygons->body << " "
               << b.nodes;
      Check((b.motion.region == "fixed") ==
                (boxes.front().motion.region == "fixed"),
            "inconsistent motion profile");
      if (b.motion.region != "fixed") {
        Check(b.polygons && b.motion.region == b.polygons->body,
              "invalid rotor identity");
        Check(!b.region_binding.empty(), "missing rotor field binding");
        config << MotionKey(b.motion) << " " << b.region_binding;
      }
      bytes += panel_bytes * b.panels;
    }
    signature = Digest(config.str());
    batch = std::clamp<U>((32ULL << 20) / bytes, 1, 8);
    if (restart) {
      std::istringstream in(record);
      U id = 0;
      auto number = [&](auto& value) {
        std::string token;
        if (!(in >> token))
          return false;
        auto end = token.data() + token.size();
        auto parsed = std::from_chars(token.data(), end, value);
        return parsed.ec == std::errc{} && parsed.ptr == end;
      };
      Check(
          number(id) && number(prefix) && number(segments) &&
              number(authorized) && (in >> std::ws).peek() == '"' &&
              (in >> std::quoted(parent)) && id == signature &&
              prefix == window.Through(start) && segments >= 0 &&
              segments <= prefix && (!prefix == !segments) &&
              (prefix ? fs::path(parent).is_absolute()
                      : parent.empty() && !authorized),
          "surface_sampling missing or incompatible checkpoint authorization. "
          "Keep the original surface names and body bindings for restart. "
          "For legacy aliases restore surface_sampling.<name>.body.");
      in >> std::ws;
      Check(in.eof(), "invalid surface_sampling checkpoint record");
    }
    amrex::Print() << "FWH_SERIES prefix=" << path
                   << " surfaces=" << boxes.size()
                   << " interval_steps=" << window.interval
                   << " start_step=" << window.begin
                   << " end_step=" << window.end << " batch=" << batch
                   << " frame_bytes=" << bytes << " authorized=" << prefix
                   << "\n";
  }
  void DiscardPending() noexcept override { stage.Discard(); }
  void Prepare(bool check_only) override {
    Check(!prepared, "duplicate surface_sampling history preparation");
    if (prefix)
      Restore(!check_only);
    prepared = !check_only;
  }
  void Frame(int step, double time,
             std::vector<RowView> const& views) override {
    bool valid = prepared && !published && views.size() == boxes.size() &&
                 step == window.Step((created ? count : prefix) + I(pending)) &&
                 time == step * dt;
    for (std::size_t i = 0; valid && i < boxes.size(); ++i) {
      auto const& v = views[i];
      auto const& b = boxes[i];
      valid = v.name == b.name && v.first == Start(b.panels) &&
              v.count == std::size_t(Count(b.panels)) &&
              (!v.count ||
               (v.data && std::all_of(v.data, v.data + v.count, Physical)));
    }
    Agree(valid, "surface_sampling incomplete or invalid frame at step " +
                     std::to_string(step));
    if (frames.size() == pending)
      frames.emplace_back(views.size());
    auto& data = frames[pending];
    for (std::size_t i = 0; i < views.size(); ++i) {
      auto const& view = views[i];
      if (view.count)
        data[i].assign(view.data, view.data + view.count);
    }
    ++pending;
    if (pending >= batch)
      Write();
  }
  void Flush(int step, bool final) override {
    Check(prepared, "unprepared surface_sampling history");
    if (published || (!final && step == last_flush))
      return;
    Agree((created ? count : prefix) + I(pending) == window.Through(step),
          "surface_sampling missing frame before flush");
    last_flush = step;
    if (created)
      VerifyName();
    Write(!created && prefix && step > initial);
    if (out.Active()) {
      if (created)
        CloseCommitted();
      else
        out.End(); // No advancement after staging an authorized prefix.
    }
    if (created && final) {
      VerifyName();
      out.Append(path + ".h5");
      auto m = OpenGroup(out.Id(), "/Metadata");
      Attribute(m, "complete", I(1), true);
      EndGroup(m);
      double close = MPI_Wtime();
      out.End();
      auto elapsed = MPI_Wtime() - close;
      close_time += elapsed;
      flush_seconds += elapsed;
    }
    if (created)
      VerifyName();
    if (final) {
      frames.clear();
      std::vector<double>().swap(components);
      auto start = MPI_Wtime();
      if (created)
        Publish(path, boxes, count, window, dt, signature);
      double xml = MPI_Wtime() - start;
      // Reduce diagnostics together after publication. Never combine the
      // durability barriers for payload, committed prefix and final seal.
      double timings[] = {data_flush,    marker_flush,  close_time,     xml,
                          flush_seconds, write_seconds, payload_seconds};
      BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, timings, 7, MPI_DOUBLE,
                                   MPI_MAX, pd::Communicator()));
      if (boxes.front().motion.region != "fixed")
        amrex::Print() << "FWH_IO data_flush=" << timings[0]
                       << " marker_flush=" << timings[1]
                       << " close=" << timings[2] << "\n";
      amrex::Print() << "FWH_FINISH frames=" << count
                     << " xml_seconds_max=" << timings[3]
                     << " flush_seconds_max=" << timings[4]
                     << " payload_seconds_max=" << timings[6]
                     << " write_seconds_max=" << timings[5] << "\n";
      published = true;
    } else if (created || !prefix) {
      Check(count == window.Through(step), "surface_sampling checkpoint count");
      auto hash = Global(local);
      std::ostringstream line;
      line << signature << " " << count << " " << segments << " " << hash << " "
           << std::quoted(created ? fs::absolute(path + ".h5").string()
                                  : std::string{});
      save_record(line.str());
    }
  }
};
} // namespace
std::unique_ptr<Receiver> MakeSeries(std::string path, SamplingWindow window,
                                     double dt, SurfaceList boxes, int start,
                                     bool restart, std::string const& record,
                                     SaveRecord save) {
  return std::make_unique<Series>(std::move(path), window, dt, std::move(boxes),
                                  start, restart, record, std::move(save));
}
} // namespace lbm3d::surface
