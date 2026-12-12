#include "UserInput.H"

#include <algorithm>
#include <charconv>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <iterator>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace lbm3d::input {
namespace {

std::string Join(Values const& words) {
  std::string result;
  for (auto const& word : words) {
    if (!result.empty())
      result += ' ';
    result += word;
  }
  return result;
}

struct Entry {
  std::string location;
  Values words;

  [[noreturn]] void Fail(std::string const& message) const {
    throw std::runtime_error(location + " = " + Join(words) + " — " + message);
  }

  template <class Number> Number NumberAt(int index = 0) const {
    auto const& text = words.at(index);
    auto const end = text.data() + text.size();
    auto const start = text.data() + (text.front() == '+');
    Number value{};
    auto const parsed = std::from_chars(start, end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end ||
        !std::isfinite(value) || (start != text.data() && *start == '-')) {
      Fail("expected a finite number of the correct type");
    }
    return value;
  }

  int Integer(int minimum, int index = 0) const {
    int const value = NumberAt<int>(index);
    if (value < minimum)
      Fail("expected an integer >= " + std::to_string(minimum));
    return value;
  }

  double Positive() const {
    double const value = NumberAt<double>();
    if (value <= 0)
      Fail("expected a positive value");
    return value;
  }
};

// Only suggest a single insertion, deletion or substitution.
bool Similar(std::string_view left, std::string_view right) {
  while (!left.empty() && !right.empty() && left.front() == right.front()) {
    left.remove_prefix(1);
    right.remove_prefix(1);
  }
  if (left.size() < right.size())
    std::swap(left, right);
  if (left.empty())
    return false;
  return left.substr(1) ==
         (left.size() == right.size() ? right.substr(1) : right);
}

class Reader {
public:
  Reader(std::string const& path, std::string const& text) : m_path(path) {
    std::istringstream lines(text);
    std::string line;
    for (int number = 1; std::getline(lines, line); ++number) {
      if (number == 1 && line.starts_with("\xef\xbb\xbf"))
        line.erase(0, 3);
      auto const location = path + ":" + std::to_string(number) + "  ";
      if (line.find('\0') != std::string::npos)
        throw std::runtime_error(location +
                                 "unexpected NUL byte in configuration");
      line = line.substr(0, line.find('#'));
      if (line.find_first_not_of(" \t\r") == std::string::npos)
        continue;
      auto const split = line.find('=');
      std::istringstream name(line.substr(0, split));
      std::string key, extra;
      if (split == std::string::npos || !(name >> key) || name >> extra ||
          line.find('=', split + 1) != std::string::npos)
        throw std::runtime_error(location + "expected key = value");
      std::istringstream values(line.substr(split + 1));
      Entry entry{location + key,
                  {std::istream_iterator<std::string>(values), {}}};
      if (entry.words.empty())
        entry.Fail("missing value");
      if (!m_entries.emplace(key, entry).second)
        entry.Fail("duplicate key");
    }
  }

  bool Has(std::string const& key) const { return m_entries.count(key) != 0; }

  Entry const& Read(std::string const& key, std::string const& target = {},
                    int count = 1, Values defaults = {}) {
    m_keys.insert(key);
    if (!Has(key)) {
      if (defaults.empty()) {
        FailMissing(key);
      }
      m_entries.emplace(key, Entry{"default " + key, std::move(defaults)});
      m_summary << "# default\n";
    }
    auto const& entry = m_entries.at(key);
    if (count && static_cast<int>(entry.words.size()) != count)
      entry.Fail("expected " + std::to_string(count) + " value(s)");
    m_summary << key << " = " << Join(entry.words) << '\n';
    if (!target.empty())
      m_parameters[target] = entry.words;
    return entry;
  }

  void Preprocess();
  void Solve();

  Configuration Finish() {
    for (auto const& [key, entry] : m_entries) {
      if (!m_keys.count(key)) {
        for (auto const& known : m_keys)
          if (Similar(key, known))
            entry.Fail("did you mean " + known + "?");
        entry.Fail("unknown or inactive key for this stage");
      }
    }
    return {std::move(m_parameters), m_summary.str()};
  }

private:
  [[noreturn]] void FailMissing(std::string const& key) const {
    for (auto const& [name, entry] : m_entries) {
      if (!m_keys.count(name) && !name.starts_with("boundary.") &&
          Similar(name, key))
        entry.Fail("did you mean " + key + "?");
    }
    throw std::runtime_error(m_path + " missing required key " + key);
  }

  std::string m_path;
  std::map<std::string, Entry> m_entries;
  std::set<std::string> m_keys;
  std::ostringstream m_summary;
  Settings m_parameters;
};

void Reader::Preprocess() {
  auto const& type = Read("case.type", "case.kind");
  if (type.words[0] != "uniform")
    type.Fail("expected uniform");
  auto const& lower = Read("domain.lower_corner", "geometry.prob_lo", 3);
  auto const& upper = Read("domain.upper_corner", "geometry.prob_hi", 3);
  auto const& cells = Read("grid.cell_counts", "amr.n_cell", 3);
  auto const& block =
      Read("grid.max_block_size_cells", "amr.max_grid_size", 1, {"32"});
  int const maximum = block.Integer(1);
  auto const& factors = Read("grid.blocking_factors", "", 3, {"8", "8", "8"});
  Read("initial.density", "case.rho").Positive();
  auto const& velocity = Read("initial.velocity", "", 3);
  double speed_squared = 0;
  double spacing = 0;
  bool open = false;
  bool inlet = false;
  Values periodic;
  for (int axis = 0; axis < 3; ++axis) {
    std::string const suffix(1, "xyz"[axis]);
    int const count = cells.Integer(1, axis);
    double const width =
        (upper.NumberAt<double>(axis) - lower.NumberAt<double>(axis)) / count;
    if (!std::isfinite(width) || width <= 0)
      upper.Fail("check domain extent on " + suffix);
    if (axis && std::abs(width / spacing - 1) >= 1e-12)
      cells.Fail("equal cell spacing required on x, y and z");
    if (!axis)
      spacing = width;
    int const factor = factors.Integer(1, axis);
    if ((factor & (factor - 1)) || maximum % factor || count % factor)
      factors.Fail("use a power of two dividing grid.cell_counts and "
                   "grid.max_block_size_cells on " +
                   suffix);
    m_parameters["amr.blocking_factor_" + suffix] = {factors.words[axis]};
    double const speed = velocity.NumberAt<double>(axis);
    speed_squared += speed * speed;
    m_parameters["case.u" + suffix] = {velocity.words[axis]};
    auto const& boundary = Read("boundary." + suffix);
    std::string value = boundary.words[0];
    if (axis == 0 && value == "velocity_inlet_density_outlet") {
      value = "inlet_outlet";
      inlet = true;
      open = true;
      if (count < 3)
        cells.Fail("x inlet/outlet needs at least 3 cells");
    } else if (axis != 0 && value == "far_field") {
      open = true;
      if (count < 2)
        cells.Fail("far field needs at least 2 cells on " + suffix);
    } else if (value != "periodic" && value != "symmetry" &&
               value != "no_slip_wall") {
      boundary.Fail("unsupported boundary for " + suffix);
    }
    if (inlet && value == "no_slip_wall")
      boundary.Fail("use periodic, symmetry or far_field with x inlet/outlet");
    periodic.push_back(value == "periodic" ? "1" : "0");
    m_parameters["case.boundary_" + suffix] = {value};
  }
  if (open) {
    if (speed_squared >= 0.09)
      velocity.Fail("open boundaries require |velocity| < 0.3");
    Read("boundary.reference_density", "case.outlet_rho").Positive();
  }
  m_parameters["amr.max_level"] = {"0"};
  m_parameters["geometry.is_periodic"] = periodic;
  m_summary << "# derived periodic = " << Join(periodic)
            << "  spacing = " << std::setprecision(17) << spacing << '\n';
}

void Reader::Solve() {
  Read("fluid.kinematic_viscosity", "physics.nu").Positive();
  if (Has("run.max_steps"))
    Read("run.max_steps", "max_step").Integer(0);
  if (Has("run.stop_simulation_time"))
    Read("run.stop_simulation_time", "stop_time").Positive();
  auto const& limit =
      Read("run.wall_time_limit_seconds", "lbm3d.wall_time_limit_s", 1, {"0"});
  double const seconds = limit.NumberAt<double>();
  if (seconds < 0)
    limit.Fail("expected nonnegative seconds");
  Read("log.progress_interval_steps", "lbm3d.progress_interval", 1, {"100"})
      .Integer(1);
  Read("log.metrics_interval_steps", "lbm3d.metrics_interval", 1, {"0"})
      .Integer(0);
  if (Has("probe.groups")) {
    auto const& groups = Read("probe.groups", "lbm3d.probe_groups", 0);
    std::set<std::string> names;
    for (auto const& group : groups.words) {
      if (!std::all_of(
              group.begin(), group.end(),
              [](unsigned char c) { return std::isalnum(c) || c == '_'; }) ||
          !names.insert(group).second)
        groups.Fail(
            "use unique names containing letters, digits and underscores");
      auto const key = "probe." + group + ".";
      auto const target = "lbm3d." + key;
      Read(key + "points_file", target + "input");
      Read(key + "output_file", target + "output");
      auto const& fields = Read(key + "fields", "", 0);
      static std::map<std::string, std::string> const components{
          {"density", "rho"},
          {"velocity_x", "ux"},
          {"velocity_y", "uy"},
          {"velocity_z", "uz"}};
      std::set<std::string> selected;
      for (auto const& field : fields.words) {
        if (!components.count(field) || !selected.insert(field).second)
          fields.Fail("select unique fields from density velocity_x velocity_y "
                      "velocity_z");
        m_parameters[target + "fields"].push_back(components.at(field));
      }
      Read(key + "interval_steps", target + "interval_steps").Integer(1);
    }
  }
  if (!Has("run.max_steps") && !Has("run.stop_simulation_time") && seconds == 0)
    throw std::runtime_error(m_path +
                             " set run.max_steps, run.stop_simulation_time or "
                             "a positive run.wall_time_limit_seconds");
}
} // namespace

Configuration Parse(std::string const& path, std::string const& text,
                    Stage stage) {
  Reader reader(path, text);
  reader.Read("package.directory", "package.path");
  if (stage == Stage::Preprocess)
    reader.Preprocess();
  else
    reader.Solve();
  return reader.Finish();
}
} // namespace lbm3d::input
