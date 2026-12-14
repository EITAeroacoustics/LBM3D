#include "UserInput.H"

#include <algorithm>
#include <charconv>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <iterator>
#include <limits>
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
  void Refinement(bool surface);
  bool ReadFacePair(std::string const& suffix, Entry const& cells, int count,
                    Values& periodic, std::ostringstream& faces,
                    bool& has_extrapolation);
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

void Reader::Refinement(bool surface) {
  auto const& mode = Read("refinement.mode");
  bool const layout = mode.words[0] == "layout";
  if (!layout && mode.words[0] != "regions")
    mode.Fail("expected regions or layout");
  bool const automatic = surface && !layout;
  auto const& option = Read("refinement.coarsen_solid_interior", "", 1,
                            {automatic ? "true" : "false"});
  if (option.words[0] != "false" && option.words[0] != "true")
    option.Fail("expected true or false");
  if (option.words[0] == "true") {
    if (!automatic)
      option.Fail("requires fixed STL and refinement.mode = regions");
    m_parameters["refinement.coarsen_solid_interior"] = {"1"};
  }
  if (layout) {
    if (!surface)
      mode.Fail("layout requires fixed STL");
    Read("refinement.layout_file", "refinement.layout_file");
    m_parameters["refinement.mode"] = {"layout"};
    return;
  }
  if (surface && Has("refinement.layout_output"))
    Read("refinement.layout_output", "refinement.layout_output");

  std::set<std::string> names;
  for (auto const& [key, entry] : m_entries) {
    if (!key.starts_with("refinement."))
      continue;
    auto const end = key.find('.', 11);
    if (end == std::string::npos)
      continue;
    auto const field = key.substr(end + 1);
    if (field != "level" && field != "lower_corner" && field != "upper_corner")
      continue;
    auto const name = key.substr(11, end - 11);
    if (name.empty() || name.front() < 'a' || name.front() > 'z' ||
        name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") !=
            std::string::npos)
      entry.Fail("use a region name matching [a-z][a-z0-9_]*");
    names.insert(name);
  }
  if (names.empty())
    mode.Fail("define at least one refinement region");
  auto const& lower = m_entries.at("domain.lower_corner");
  auto const& upper = m_entries.at("domain.upper_corner");
  auto const& cells = m_entries.at("grid.cell_counts");
  std::map<int, Values> boxes;
  for (auto const& name : names) {
    auto const prefix = "refinement." + name + ".";
    auto const& number = Read(prefix + "level");
    int const level = number.Integer(1);
    if (level > 16)
      number.Fail("expected level 1..16");
    auto const& lo = Read(prefix + "lower_corner", "", 3);
    auto const& hi = Read(prefix + "upper_corner", "", 3);
    auto& bounds = boxes[level];
    if (!surface && !bounds.empty())
      number.Fail("without STL only one region per level is supported");
    Values box(6);
    for (int d = 0; d < 3; ++d) {
      double const a = lower.NumberAt<double>(d), b = upper.NumberAt<double>(d);
      double const left = lo.NumberAt<double>(d),
                   right = hi.NumberAt<double>(d);
      if (!(a <= left && left < right && right <= b))
        hi.Fail("invalid region bounds on " + std::string(1, "xyz"[d]));
      auto const count = static_cast<long long>(cells.Integer(1, d))
                         << (level - 1);
      if (count > std::numeric_limits<int>::max() / 2)
        number.Fail("level exceeds grid index range");
      auto index = [&](double x) {
        double const t = ((x - a) / (b - a)) * count;
        double const nearest = std::round(t);
        return std::abs(t - nearest) <=
                       16 * std::numeric_limits<double>::epsilon() *
                           std::max(1., std::abs(t))
                   ? nearest
                   : t;
      };
      int const first = static_cast<int>(std::floor(index(left)));
      int const end = static_cast<int>(std::ceil(index(right)));
      if (end <= first)
        hi.Fail("region is below coordinate resolution");
      if (first < 2 || end > count - 2)
        number.Fail("need two parent cells inside domain on " +
                    std::string(1, "xyz"[d]));
      box[d] = std::to_string(first);
      box[d + 3] = std::to_string(end - 1);
    }
    bounds.insert(bounds.end(), box.begin(), box.end());
  }
  int const finest = boxes.rbegin()->first;
  m_parameters["refinement.mode"] = {"regions"};
  m_parameters["refinement.n_levels"] = {std::to_string(finest + 1)};
  for (int level = 1; level <= finest; ++level) {
    if (!boxes.contains(level))
      mode.Fail("missing region for level " + std::to_string(level));
    auto const prefix = "refinement.level" + std::to_string(level) + ".";
    m_parameters[prefix + "parent_boxes"] = boxes.at(level);
  }
}

// Only a single-level uniform case can carry independent face states (V19).
bool Reader::ReadFacePair(std::string const& suffix, Entry const& cells,
                          int count, Values& periodic,
                          std::ostringstream& faces, bool& has_extrapolation) {
  bool has_open = false;
  auto const prefix = "boundary." + suffix;
  auto const& lower_face =
      Read(prefix + "_min.type", "case." + suffix + "_min.type");
  auto const& upper_face =
      Read(prefix + "_max.type", "case." + suffix + "_max.type");
  auto const& low = lower_face.words.front();
  auto const& high = upper_face.words.front();
  if ((low == "periodic") != (high == "periodic"))
    lower_face.Fail("both faces must be periodic on " + suffix);
  periodic.push_back(low == "periodic" ? "1" : "0");
  bool extrapolate = false;
  for (int side = 0; side < 2; ++side) {
    auto const& face = side ? upper_face : lower_face;
    auto const& type = face.words.front();
    auto const name = suffix + (side ? "_max." : "_min.");
    auto const key = "boundary." + name;
    auto const target = "case." + name;
    faces << " " << name.substr(0, name.size() - 1) << "=" << type;
    if (type == "periodic" || type == "symmetry" || type == "no_slip_wall" ||
        type == "slip_wall")
      continue;
    has_open = true;
    if (type != "far_field" && type != "velocity_inlet" &&
        type != "density_outlet")
      face.Fail("unknown boundary type");
    if (type != "far_field") {
      extrapolate = true;
      if (count < 3)
        cells.Fail(suffix + " inlet/outlet needs at least 3 cells");
    } else if (count < 2)
      cells.Fail("far field needs at least 2 cells on " + suffix);
    if (type != "velocity_inlet")
      Read(key + "density", target + "density").Positive();
    if (type != "density_outlet") {
      auto const& prescribed = Read(key + "velocity", target + "velocity", 3);
      double speed_squared = 0;
      for (int d = 0; d < 3; ++d) {
        double const speed = prescribed.NumberAt<double>(d);
        speed_squared += speed * speed;
      }
      if (speed_squared >= 0.09)
        prescribed.Fail("open boundaries require |velocity| < 0.3");
    }
  }
  if (extrapolate) {
    if (has_extrapolation)
      lower_face.Fail("velocity inlet and density outlet must lie on one axis");
    auto const open = [](std::string const& type) {
      return type == "velocity_inlet" || type == "density_outlet" ||
             type == "far_field";
    };
    if (!open(low) || !open(high) || low == high)
      lower_face.Fail(
          "pair inlet or outlet with the other type or far_field on " + suffix);
    has_extrapolation = true;
  }
  return has_open;
}

void Reader::Preprocess() {
  auto const& type = Read("case.type", "case.kind");
  auto const& kind = type.words.front();
  Entry const* velocity = nullptr;
  bool const sphere = kind == "sphere_static";
  bool const surface = sphere || kind == "fixed_stl";
  if (Has("refinement.n_levels"))
    Read("refinement.n_levels")
        .Fail("remove refinement.n_levels; the level count is derived from "
              "the named regions or layout file");
  bool const refined = surface || Has("refinement.mode");
  if (surface) {
    Read("surface.stl_file", "surface.stl_file");
    auto const& sub =
        Read("surface.eb_subdivisions", "surface.eb_subdivisions", 1, {"4"});
    if (Has("surface.eb_wall_sampling")) {
      auto const& sampling =
          Read("surface.eb_wall_sampling", "surface.eb_wall_sampling");
      if (sampling.Integer(0) > 1)
        sampling.Fail("expected 0 or 1");
    }
    if (Has("surface.eb_wall_guard")) {
      auto const& guard =
          Read("surface.eb_wall_guard", "surface.eb_wall_guard");
      if (guard.Integer(0) > 1)
        guard.Fail("expected 0 or 1");
    }
    int n = sub.Integer(2);
    if (n != 2 && n != 4 && n != 8)
      sub.Fail("expected 2, 4 or 8");
    if (!sphere)
      m_parameters["case.kind"] = {"uniform"};
  }
  if (refined) {
    if (kind == "square_duct")
      type.Fail("fixed refinement does not support body force");
  }
  if (sphere) {
    velocity = &Read("initial.velocity", "", 3);
    auto const& perturbation =
        Read("initial.wake_perturbation_amplitude",
             "sphere.wake_perturbation_amplitude", 1, {"0"});
    double amplitude = perturbation.NumberAt<double>();
    if (amplitude < 0)
      perturbation.Fail("expected nonnegative amplitude");
    if (amplitude > 0) {
      Read("sphere.radius", "sphere.radius").Positive();
      auto const& center = Read("sphere.center", "", 3);
      for (int d = 0; d < 3; ++d) {
        center.NumberAt<double>(d);
        m_parameters[std::string("sphere.center_") + "xyz"[d]] = {
            center.words[d]};
      }
    }
  } else if (kind == "uniform" || kind == "fixed_stl") {
    Read("initial.density", "case.rho").Positive();
    velocity = &Read("initial.velocity", "", 3);
  } else if (kind == "tgv") {
    Read("initial.velocity_amplitude", "tgv.U0").NumberAt<double>();
  } else if (kind == "square_duct") {
    Read("force.density_y", "duct.force_y").Positive();
  } else {
    type.Fail("expected uniform, tgv, square_duct, fixed_stl or sphere_static");
  }
  auto const& lower = Read("domain.lower_corner", "geometry.prob_lo", 3);
  auto const& upper = Read("domain.upper_corner", "geometry.prob_hi", 3);
  auto const& cells = Read("grid.cell_counts", "amr.n_cell", 3);
  auto const& block = Read("grid.max_block_size_cells", "", 0, {"32"});
  if (block.words.size() != 1 && block.words.size() != 3)
    block.Fail("expected one size or three axis sizes");
  m_parameters["amr.max_grid_size"] = {block.words.front()};
  auto const& factors = Read("grid.blocking_factors", "", 3, {"8", "8", "8"});
  double speed_squared = 0;
  double spacing = 0;
  bool open = false;
  bool inlet = false;
  bool const by_face = !Has("boundary.x");
  bool const per_face = by_face && kind == "uniform" && !refined &&
                        !Has("boundary.reference_density");
  // Common-state layouts use the prescribed inflow for the inlet, ambient
  // far field and sponge. The initial macro field remains independent.
  auto const* inflow =
      !per_face && by_face && velocity && Has("boundary.x_min.velocity")
          ? &Read("boundary.x_min.velocity", "case.inlet_velocity", 3)
          : velocity;
  bool has_extrapolation = false;
  Values periodic;
  std::ostringstream faces;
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
    int const maximum = block.Integer(1, block.words.size() == 1 ? 0 : axis);
    if (block.words.size() == 3)
      m_parameters["amr.max_grid_size_" + suffix] = {block.words[axis]};
    int const factor = factors.Integer(1, axis);
    if ((factor & (factor - 1)) || maximum % factor || count % factor)
      factors.Fail("use a power of two dividing grid.cell_counts and "
                   "grid.max_block_size_cells on " +
                   suffix);
    m_parameters["amr.blocking_factor_" + suffix] = {factors.words[axis]};
    auto const key = "boundary." + suffix;
    if (by_face ? Has(key) : Has(key + "_min.type") || Has(key + "_max.type"))
      Read(by_face ? key
                   : key + (Has(key + "_min.type") ? "_min.type" : "_max.type"))
          .Fail("do not mix axis and face boundary keys");
    if (per_face) {
      velocity->NumberAt<double>(axis);
      m_parameters["case.u" + suffix] = {velocity->words[axis]};
      if (ReadFacePair(suffix, cells, count, periodic, faces,
                       has_extrapolation))
        open = true;
      continue;
    }
    auto const& boundary = Read(by_face ? key + "_min.type" : key);
    auto const normalize = [](std::string const& name) {
      return name == "slip_wall" ? std::string("symmetry") : name;
    };
    std::string value = normalize(boundary.words[0]);
    if (by_face) {
      auto const& high = Read(key + "_max.type");
      auto const upper_type = normalize(high.words[0]);
      if (axis == 0 && value == "velocity_inlet" &&
          upper_type == "density_outlet")
        value = "velocity_inlet_density_outlet";
      else if (value != upper_type || value == "velocity_inlet_density_outlet")
        high.Fail("unsupported boundary pair on " + suffix + ": " + key +
                  "_min.type = " + boundary.words[0] +
                  ". Pair periodic faces, use matching wall or far-field "
                  "types, or use velocity_inlet/density_outlet on x");
    }
    bool const inlet_pair = value == "velocity_inlet_density_outlet";
    faces << " " << suffix << "_min=" << (inlet_pair ? "velocity_inlet" : value)
          << " " << suffix
          << "_max=" << (inlet_pair ? "density_outlet" : value);
    if (refined && !surface && value != "periodic")
      boundary.Fail("nested refinement requires periodic boundaries");
    if (!velocity) {
      std::string expected =
          kind == "square_duct" && axis != 1 ? "no_slip_wall" : "periodic";
      if (value != expected)
        boundary.Fail(kind + " requires " + expected + " on " + suffix);
      periodic.push_back(value == "periodic" ? "1" : "0");
      continue;
    }
    velocity->NumberAt<double>(axis);
    double const speed = inflow->NumberAt<double>(axis);
    speed_squared += speed * speed;
    m_parameters[(sphere ? "sphere.u" : "case.u") + suffix] = {
        velocity->words[axis]};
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
    if (surface) {
      if (axis == 0 ? (value != "periodic" && !inlet) : value == "no_slip_wall")
        boundary.Fail("STL requires periodic or open x and periodic, symmetry "
                      "or far_field sides");
      if (sphere) {
        if (axis == 0)
          m_parameters["sphere.inlet_outlet"] = {inlet ? "1" : "0"};
        else
          m_parameters["sphere.boundary_" + suffix] = {value};
      }
      for (auto side : {"_min", "_max"}) {
        auto prefix = "sponge." + suffix + side + ".";
        auto key = prefix + "thickness_cells";
        auto strength = prefix + "maximum_strength";
        if (!Has(key) && !Has(strength))
          continue;
        auto const& thickness = Read(key, key);
        int size = thickness.Integer(0);
        if (size >= count ||
            (size &&
             (!inlet || (axis && value != "far_field" && value != "symmetry"))))
          thickness.Fail("use an open or mirror face with x inlet/outlet and "
                         "thickness below the axis size");
        if (size && value == "symmetry" && speed != 0)
          thickness.Fail(
              "mirror sponge requires zero normal reference velocity");
        if (Has(strength))
          Read(strength, strength).Positive();
      }
    }
    if (!sphere)
      m_parameters["case.boundary_" + suffix] = {value};
  }
  if (kind == "uniform" && !refined && Has("force.density_x")) {
    auto const& force = Read("force.density_x", "case.force_x");
    if (force.NumberAt<double>() != 0 && open)
      force.Fail("open boundaries require zero force; remove force.density_x "
                 "or set it to 0 with an inlet, outlet or far_field");
  }
  if (inflow != velocity && (!inlet || inflow->NumberAt<double>(0) <= 0))
    inflow->Fail("requires an x_min velocity_inlet and inward ux > 0");
  if (open && !per_face) {
    if (speed_squared >= 0.09)
      inflow->Fail("open boundaries require |velocity| < 0.3");
    Read("boundary.reference_density",
         sphere ? "sphere.outlet_density" : "case.outlet_rho")
        .Positive();
  }
  m_parameters["amr.max_level"] = {"0"};
  if (refined)
    Refinement(surface);
  m_parameters["geometry.is_periodic"] = periodic;
  m_summary << "# effective boundaries" << faces.str() << '\n';
  m_summary << "# derived periodic = " << Join(periodic)
            << "  spacing = " << std::setprecision(17) << spacing << '\n';
}

void Reader::Solve() {
  auto const& model =
      Read("turbulence.model", "turbulence.model", 1, {"laminar"});
  if (model.words[0] == "smagorinsky") {
    auto const& coefficient = Read("turbulence.cs", "turbulence.cs");
    if (coefficient.NumberAt<double>() < 0.0)
      coefficient.Fail("expected a nonnegative Smagorinsky coefficient");
  } else if (model.words[0] != "laminar") {
    model.Fail("expected laminar or smagorinsky");
  }
  auto const& wall = Read("wall.model", "wall.model", 1, {"resolved"});
  if (wall.words[0] == "spalding") {
    if (model.words[0] != "smagorinsky")
      wall.Fail("wall.model=spalding requires smagorinsky");
    Read("wall.sample_layer", "wall.sample_layer", 1, {"1"}).Integer(1);
  } else if (wall.words[0] == "eb_spalding") {
    if (model.words[0] != "smagorinsky")
      wall.Fail("wall.model=eb_spalding requires smagorinsky");
  } else if (wall.words[0] != "resolved")
    wall.Fail("expected resolved, spalding or eb_spalding");
  if (Has("run.benchmark")) {
    auto const& benchmark = Read("run.benchmark");
    if (benchmark.words[0] != "t16")
      benchmark.Fail("expected t16");
    if (model.words[0] != "laminar" || wall.words[0] != "resolved")
      benchmark.Fail("t16 requires turbulence.model=laminar and "
                     "wall.model=resolved");
    Read("fluid.kinematic_viscosity", "physics.nu").Positive();
    if (Read("run.max_steps", "max_step", 1, {"60"}).Integer(1) != 60)
      benchmark.Fail("t16 requires exactly 60 steps");
    m_parameters["lbm3d.timing"] = {"1"};
    m_parameters["lbm3d.progress_interval"] = {"60"};
    m_parameters["package.mapping_detail"] = {"1"};
    m_parameters["amrex.the_arena_init_size"] = {"0"};
    m_summary << "# T16 warmup=10 measured=50 mapping_detail=1 "
                 "arena_init_size=0 result_output=off\n";
    return;
  }
  if (Has("loads.interval_steps"))
    Read("loads.interval_steps", "ibm.load_interval").Integer(0);
  if (Has("restart.path"))
    Read("restart.path", "restart.path");
  if (Has("checkpoint.prefix"))
    Read("checkpoint.prefix", "checkpoint.prefix");
  if (Has("checkpoint.hdf5_driver")) {
    auto const& driver =
        Read("checkpoint.hdf5_driver", "checkpoint.hdf5_driver");
    if (!Has("checkpoint.prefix") ||
        (driver.words[0] != "auto" && driver.words[0] != "mpio" &&
         driver.words[0] != "subfiling"))
      driver.Fail("set checkpoint.prefix and select auto, mpio or subfiling");
  }
  if (Has("checkpoint.interval"))
    Read("checkpoint.interval", "checkpoint.interval").Integer(1);
  if (Has("run.population_budget_mib"))
    Read("run.population_budget_mib", "lbm3d.population_budget_mib").Integer(1);
  if (Has("run.mapping"))
    Read("run.mapping", "lbm3d.mapping");
  if (Has("run.mapping_weights"))
    Read("run.mapping_weights", "lbm3d.mapping_weights", 4);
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
  for (std::string key : {"plane", "plane2"}) {
    auto base = key + ".";
    if (!Has(base + "output_file") && !Has(base + "axis") &&
        !Has(base + "cell_index") && !Has(base + "position"))
      continue;
    auto target = "lbm3d.sample_" + key + "_";
    auto const& file = Read(base + "output_file", target + "path");
    auto const& path = file.words.front();
    bool csv = path.ends_with(".csv");
    if (!csv && !path.ends_with(".xdmf") && !path.ends_with(".h5"))
      file.Fail("expected a .csv, .xdmf or .h5 file");
    auto const& axis = Read(base + "axis");
    auto direction = std::string("xyz").find(axis.words.front());
    if (axis.words.front().size() != 1 || direction == std::string::npos)
      axis.Fail("expected x, y or z");
    m_parameters[target + "axis"] = {std::to_string(direction)};
    if (Has(base + "position")) {
      if (csv || Has(base + "cell_index"))
        file.Fail("position requires XDMF output without cell_index");
      Read(base + "position", target + "position").NumberAt<double>();
    } else
      Read(base + "cell_index", target + "index").Integer(0);
  }
  if (Has("series.interval_steps"))
    Read("series.interval_steps", "lbm3d.series_interval_steps").Integer(1);
  if (Has("volume.output_file")) {
    auto const& file = Read("volume.output_file", "lbm3d.volume_path");
    if (!file.words[0].ends_with(".xdmf") && !file.words[0].ends_with(".h5"))
      file.Fail("expected a .xdmf or .h5 file");
  }
  if (Has("surface.density_file")) {
    auto const& file =
        Read("surface.density_file", "lbm3d.surfel_density_path");
    if (!file.words[0].ends_with(".xdmf") && !file.words[0].ends_with(".h5"))
      file.Fail("expected a .xdmf or .h5 file");
  }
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
  if (reader.Has("log.resource_usage")) {
    auto const& option =
        reader.Read("log.resource_usage", "lbm3d.resource_usage");
    if (option.Integer(0) > 1 || reader.Has("run.benchmark"))
      option.Fail("expected 0 or 1 outside benchmark mode");
  }
  if (stage == Stage::Preprocess)
    reader.Preprocess();
  else
    reader.Solve();
  return reader.Finish();
}
} // namespace lbm3d::input
