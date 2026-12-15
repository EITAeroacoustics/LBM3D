#include "DiagnosticOptions.H"
#include "ProbeSeries.H"
#include "ScientificOutput.H"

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

void DeclareField(input::FilePlan& files, std::string const& key,
                  std::string const& path) {
  if (path.empty())
    return;
  if (!IsScientificOutput(path)) {
    files.Output(key, path, "plane output");
    files.Output(key, path + ".partial", "plane output");
    return;
  }
  auto file = std::filesystem::path(path);
  auto const stem = file.stem().string();
  if (stem.empty() || stem.find_first_of("<>&\":\r\n") != std::string::npos)
    throw std::runtime_error("Invalid XDMF output filename: " + path);
  auto const xml = file.replace_extension(".xdmf").string();
  for (auto const& target :
       {xml, xml + ".tmp", file.replace_extension(".h5").string()})
    files.Output(key, target, "plane output, surface or volume", true);
}

namespace {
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
    if (!options.Has(base + "output_file") && !options.Has(base + "axis") &&
        !options.Has(base + "cell_index") && !options.Has(base + "position"))
      continue;
    auto target = "lbm3d.sample_" + key + "_";
    auto const& file = options.Read(base + "output_file", target + "path");
    auto const& path = file.words.front();
    bool csv = path.ends_with(".csv");
    if (!csv && !IsScientificOutput(path))
      file.Fail("expected a .csv, .xdmf or .h5 file");
    DeclareField(options.Files(), base + "output_file", path);
    auto const& axis = options.Read(base + "axis");
    auto direction = std::string("xyz").find(axis.words.front());
    if (axis.words.front().size() != 1 || direction == std::string::npos)
      axis.Fail("expected x, y or z");
    options.Set(target + "axis", {std::to_string(direction)});
    if (options.Has(base + "position")) {
      if (csv || options.Has(base + "cell_index"))
        file.Fail("position requires XDMF output without cell_index");
      options.Read(base + "position", target + "position").NumberAt<double>();
    } else
      options.Read(base + "cell_index", target + "index").Integer(0);
  }
  if (options.Has("series.interval_steps"))
    options.Read("series.interval_steps", "lbm3d.series_interval_steps")
        .Integer(1);
  for (auto const& [key, target] :
       {std::pair{"volume.output_file", "lbm3d.volume_path"},
        std::pair{"surface.density_file", "lbm3d.surfel_density_path"}}) {
    if (!options.Has(key))
      continue;
    auto const& file = options.Read(key, target);
    if (!IsScientificOutput(file.words.front()))
      file.Fail("expected a .xdmf or .h5 file");
    DeclareField(options.Files(), key, file.words.front());
  }
  ReadProbes(options);
}
} // namespace lbm3d
