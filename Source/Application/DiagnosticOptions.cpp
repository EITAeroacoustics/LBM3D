#include "DiagnosticOptions.H"
#include "ProbeSeries.H"
#include "VolumeFormat.H"

#include <UserInput.H>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <map>
#include <set>
#include <stdexcept>

namespace lbm3d {
namespace {
auto const& ProbeComponents() {
  // User names are dimensionless density and lattice velocity components.
  static std::map<std::string, std::string> const fields{{"density", "rho"},
                                                         {"velocity_x", "ux"},
                                                         {"velocity_y", "uy"},
                                                         {"velocity_z", "uz"}};
  return fields;
}
} // namespace

bool ValidProbeName(std::string const& name) {
  return !name.empty() &&
         std::all_of(name.begin(), name.end(), [](unsigned char c) {
           return std::isalnum(c) || c == '_';
         });
}

bool ValidPointInterpolation(std::string const& mode) {
  return mode == "cell" || mode == "linear";
}

bool ValidProbeField(std::string const& field) {
  auto const& fields = ProbeComponents();
  return std::any_of(fields.begin(), fields.end(),
                     [&](auto const& item) { return item.second == field; });
}

void DeclareProbe(input::FilePlan& files, std::string const& key,
                  std::string const& points, std::string const& output) {
  files.Input(points);
  files.Output(key, output, "probe output");
  files.Output(key, ProbeSeries::PartialOutputPath(output), "probe output");
}

static void CheckFieldPrefix(std::string const& key, std::string const& path) {
  auto const name = std::filesystem::path(path).filename();
  if (name.empty() || name == "." || name == ".." || name.has_extension())
    throw std::runtime_error(
        key + ": expected an output prefix without a file extension");
  if (name.string().find_first_of("<>&\":\r\n") != std::string::npos)
    throw std::runtime_error("Invalid XDMF output filename: " + path);
}

void DeclareField(input::FilePlan& files, std::string const& key,
                  std::string const& path) {
  if (path.empty())
    return;
  CheckFieldPrefix(key, path);
  auto const xml = path + ".xdmf";
  for (auto const& target : {xml, xml + ".tmp", path + ".h5"})
    files.Output(key, target, "plane output, surface or volume", true);
}

VolumeFormat ParseVolumeFormat(std::string const& name) {
  if (name == "xdmf")
    return VolumeFormat::Xdmf;
  if (name == "plotfile")
    return VolumeFormat::Plotfile;
  if (name == "cgns") {
#if LBM_ENABLE_CGNS
    return VolumeFormat::Cgns;
#else
    throw std::runtime_error(
        "volume.format = cgns requires LBM_ENABLE_CGNS=ON");
#endif
  }
  throw std::runtime_error("volume.format expects xdmf, plotfile or cgns");
}

void DeclareVolume(input::FilePlan& files, std::string const& key,
                   VolumeRequest const& request) {
  if (request.format == VolumeFormat::Xdmf)
    return DeclareField(files, key, request.prefix);
  CheckFieldPrefix(key, request.prefix);
  files.Output(key, request.Directory(), "volume directory", true);
}

namespace {
void ReadField(input::OptionReader& options, std::string const& key,
               std::string const& target) {
  auto const& entry = options.Read(key, target);
  DeclareField(options.Files(), key, entry.words.front());
}

void ReadSurfaces(input::OptionReader& options) {
  std::string const prefix = "surface_sampling.";
  std::set<std::string> names;
  bool active = false;
  for (auto const& [key, entry] : options.Entries()) {
    if (key.rfind(prefix, 0) != 0)
      continue;
    active = true;
    auto dot = key.find('.', prefix.size());
    if (dot == std::string::npos)
      continue;
    auto name = key.substr(prefix.size(), dot - prefix.size());
    if (!ValidProbeName(name))
      entry.Fail("invalid sampling surface name");
    names.insert(name);
  }
  if (!active)
    return;
  auto const key = prefix + "output";
  auto const& output = options.Read(key, key);
  auto path = output.words.front();
  auto leaf = std::filesystem::path(path).filename().string();
  if (leaf.empty() || leaf == "." || leaf == ".." ||
      leaf.find_first_of("<>&\":\\") != std::string::npos ||
      std::filesystem::path(leaf).extension() == ".h5" ||
      std::filesystem::path(leaf).extension() == ".xdmf")
    output.Fail("use a file prefix without .xdmf or .h5");
  for (auto suffix : {".h5", ".xdmf", ".xdmf.tmp"})
    options.Files().Output(key, path + suffix, "surface sampling", true);
  auto every =
      options
          .Read(prefix + "interval_steps", prefix + "interval_steps", 1, {"1"})
          .Integer(1);
  auto start =
      options.Read(prefix + "start_step", prefix + "start_step", 1, {"1"})
          .Integer(1);
  if (options.Has(prefix + "end_step")) {
    auto const& end = options.Read(prefix + "end_step", prefix + "end_step");
    if (end.Integer(1) / every <= (start - 1) / every)
      end.Fail("empty sampling window");
  }
  // Named solids use the body ID as the archive surface name.
  // Keep the short key in the replayable user configuration.
  std::set<std::string> bodies;
  if (options.Has(prefix + "bodies")) {
    auto const& list = options.Read(prefix + "bodies", "", 0);
    for (auto const& body : list.words) {
      if (!ValidProbeName(body))
        list.Fail("invalid sampling body " + body +
                  " (use letters, digits and underscores)");
      if (!bodies.insert(body).second)
        list.Fail("duplicate surface_sampling body " + body);
      if (!names.insert(body).second)
        list.Fail("sampling surface name conflict: " + body +
                  " already declared; remove the redundant declaration or "
                  "rename the permeable surface");
      auto k = prefix + body + ".";
      options.Set(k + "type", {"solid"});
      options.Set(k + "body", {body});
      options.Report("sampling surface " + body + " from body " + body);
    }
  }
  if (names.empty())
    output.Fail("declare at least one named sampling surface");
  for (auto const& id : names) {
    if (bodies.count(id))
      continue;
    auto k = prefix + id + ".";
    if (options.Has(k + "spacing"))
      options.Read(k + "spacing")
          .Fail("remove spacing; permeable panels follow the local flow grid");
    if (options.Has(k + "body"))
      options.Read(k + "body")
          .Fail("use surface_sampling.bodies for named solids");
    bool const shape_set = options.Has(k + "shape");
    if (!shape_set && !options.Has(k + "type"))
      output.Fail(k + "specify shape or type = solid for an anonymous wall");
    auto const& type = options.Read(k + "type", k + "type", 1,
                                    {shape_set ? "permeable" : "solid"});
    if (type.words.front() == "solid") {
      if (shape_set)
        type.Fail("solid cannot specify shape");
      continue;
    }
    if (type.words.front() != "permeable")
      type.Fail("expected permeable or solid");
    auto const& shape = options.Read(k + "shape", k + "shape");
    if (shape.words.front() == "cylinder") {
      auto const& axis = options.Read(k + "axis");
      auto direction = std::string("xyz").find(axis.words.front());
      if (axis.words.front().size() != 1 || direction == std::string::npos)
        axis.Fail("expected x, y or z");
      options.Set(k + "axis", {std::to_string(direction)});
      auto const& center = options.Read(k + "center", k + "center", 3);
      for (int a = 0; a < 3; ++a)
        center.NumberAt<double>(a);
      options.Read(k + "length", k + "length").Positive();
      options.Read(k + "radius", k + "radius").Positive();
      continue;
    }
    if (shape.words.front() != "box")
      shape.Fail("expected box or cylinder");
    auto const& lo = options.Read(k + "lower_corner", k + "lower_corner", 3);
    auto const& hi = options.Read(k + "upper_corner", k + "upper_corner", 3);
    for (int a = 0; a < 3; ++a)
      if (hi.NumberAt<double>(a) <= lo.NumberAt<double>(a))
        hi.Fail("upper corner must exceed lower corner");
  }
  options.Set(prefix + "names", input::Values(names.begin(), names.end()));
}

void ReadProbes(input::OptionReader& options) {
  if (!options.Has("probe.groups"))
    return;
  auto const& groups = options.Read("probe.groups", "lbm3d.probe_groups", 0);
  auto const& components = ProbeComponents();
  std::set<std::string> names;
  for (auto const& group : groups.words) {
    if (!ValidProbeName(group) || !names.insert(group).second)
      groups.Fail(
          "use unique names containing letters, digits and underscores");
    auto const key = "probe." + group + ".";
    auto const target = "lbm3d." + key;
    auto const& points = options.Read(key + "points_file", target + "input");
    if (options.Has(key + "interpolation")) {
      auto const& mode =
          options.Read(key + "interpolation", target + "interpolation");
      if (!ValidPointInterpolation(mode.words.front()))
        mode.Fail("expected cell or linear");
    }
    auto const output_key = key + "output_file";
    auto const& output = options.Read(output_key, target + "output");
    auto const& fields = options.Read(key + "fields", "", 0);
    input::Values selected;
    for (auto const& field : fields.words) {
      auto const it = components.find(field);
      if (it == components.end() || std::find(selected.begin(), selected.end(),
                                              it->second) != selected.end())
        fields.Fail("select unique fields from density velocity_x velocity_y "
                    "velocity_z");
      selected.push_back(it->second);
    }
    options.Set(target + "fields", std::move(selected));
    // No implicit cadence for user groups. Intervals count synchronized coarse
    // steps.
    options.Read(key + "interval_steps", target + "interval_steps").Integer(1);
    DeclareProbe(options.Files(), output_key, points.words.front(),
                 output.words.front());
  }
}
} // namespace

void ReadDiagnosticOptions(input::OptionReader& options) {
  if (options.Has("log.field_summary")) {
    auto const& summary =
        options.Read("log.field_summary", "lbm3d.field_summary");
    if (summary.Integer(0) > 1)
      summary.Fail("expected 0 or 1");
  }
#if LBM_ENABLE_TEST_HOOKS
  if (options.Has("test.observer_cell")) {
    auto const& cell =
        options.Read("test.observer_cell", "test.observer_cell", 4);
    for (int i = 0; i < 4; ++i)
      cell.Integer(0, i);
  }
#endif
  for (std::string key : {"plane", "plane2"}) {
    auto base = key + ".";
    if (!options.Has(base + "output") && !options.Has(base + "axis") &&
        !options.Has(base + "cell_index") && !options.Has(base + "position"))
      continue;
    auto target = "lbm3d.sample_" + key + "_";
    ReadField(options, base + "output", target + "path");
    auto const& axis = options.Read(base + "axis");
    auto direction = std::string("xyz").find(axis.words.front());
    if (axis.words.front().size() != 1 || direction == std::string::npos)
      axis.Fail("expected x, y or z");
    options.Set(target + "axis", {std::to_string(direction)});
    if (options.Has(base + "position")) {
      if (options.Has(base + "cell_index"))
        axis.Fail("position and cell_index are mutually exclusive");
      options.Read(base + "position", target + "position").NumberAt<double>();
    } else
      options.Read(base + "cell_index", target + "index").Integer(0);
  }
  if (options.Has("series.interval_steps"))
    options.Read("series.interval_steps", "lbm3d.series_interval_steps")
        .Integer(1);
  if (options.Has("volume.output") || options.Has("volume.format") ||
      options.Has("volume.max_staging_mib")) {
    VolumeRequest request;
    request.prefix =
        options.Read("volume.output", "lbm3d.volume_path").words.front();
    if (options.Has("volume.format"))
      request.format = ParseVolumeFormat(
          options.Read("volume.format", "lbm3d.volume_format").words.front());
    if (options.Has("volume.max_staging_mib")) {
      auto const& limit = options.Read("volume.max_staging_mib",
                                       "lbm3d.volume_max_staging_mib");
      if (request.format == VolumeFormat::Xdmf)
        limit.Fail("volume.max_staging_mib requires plotfile or cgns");
      limit.Integer(1);
    }
    DeclareVolume(options.Files(), "volume.output", request);
  }
  for (auto const& [key, target] :
       {std::pair{"surface.output", "lbm3d.surfel_density_path"},
        std::pair{"wall.output", "lbm3d.wall_path"}}) {
    if (!options.Has(key))
      continue;
    ReadField(options, key, target);
  }
  ReadProbes(options);
  ReadSurfaces(options);
}

} // namespace lbm3d
