#include "CaseRegistry.H"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <utility>

namespace lbm3d::preprocess {
using input::Entry;
using input::OptionReader;
using input::Values;
namespace {
void ReadRefinement(OptionReader& options, bool surface, Entry const& lower,
                    Entry const& upper, Entry const& cells) {
  auto const& mode = options.Read("refinement.mode");
  bool const layout = mode.words[0] == "layout";
  if (!layout && mode.words[0] != "regions")
    mode.Fail("expected regions or layout");
  bool const automatic = surface && !layout;
  auto const& option = options.Read("refinement.coarsen_solid_interior", "", 1,
                                    {automatic ? "true" : "false"});
  if (option.words[0] != "false" && option.words[0] != "true")
    option.Fail("expected true or false");
  if (option.words[0] == "true") {
    if (!automatic)
      option.Fail("requires fixed STL and refinement.mode = regions");
    options.Set("refinement.coarsen_solid_interior", {"1"});
  }
  if (layout) {
    if (!surface)
      mode.Fail("layout requires fixed STL");
    options.Read("refinement.layout_file", "refinement.layout_file");
    options.Set("refinement.mode", {"layout"});
    return;
  }
  if (surface && options.Has("refinement.layout_output"))
    options.Read("refinement.layout_output", "refinement.layout_output");

  std::set<std::string> names;
  for (auto const& [key, entry] : options.Entries()) {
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
  std::map<int, Values> boxes;
  for (auto const& name : names) {
    auto const prefix = "refinement." + name + ".";
    auto const& number = options.Read(prefix + "level");
    int const level = number.Integer(1);
    if (level > 16)
      number.Fail("expected level 1..16");
    auto const& lo = options.Read(prefix + "lower_corner", "", 3);
    auto const& hi = options.Read(prefix + "upper_corner", "", 3);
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
  options.Set("refinement.mode", {"regions"});
  options.Set("refinement.n_levels", {std::to_string(finest + 1)});
  for (int level = 1; level <= finest; ++level) {
    if (!boxes.contains(level))
      mode.Fail("missing region for level " + std::to_string(level));
    auto const prefix = "refinement.level" + std::to_string(level) + ".";
    options.Set(prefix + "parent_boxes", std::move(boxes.at(level)));
  }
}

// Only a single-level uniform case can carry independent face states.
bool ReadFacePair(OptionReader& options, std::string const& suffix,
                  Entry const& cells, int count, Values& periodic,
                  std::ostringstream& faces, bool& has_extrapolation) {
  bool has_open = false;
  auto const prefix = "boundary." + suffix;
  auto const& lower_face =
      options.Read(prefix + "_min.type", "case." + suffix + "_min.type");
  auto const& upper_face =
      options.Read(prefix + "_max.type", "case." + suffix + "_max.type");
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
      options.Read(key + "density", target + "density").Positive();
    if (type != "density_outlet") {
      auto const& prescribed =
          options.Read(key + "velocity", target + "velocity", 3);
      for (int d = 0; d < 3; ++d)
        prescribed.NumberAt<double>(d);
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

// Fixed EB2 cases store one reference state for all open faces and the
// sponge. Require explicit face values and check agreement before packing.
void ReadSurfaceState(OptionReader& options, VelocityInput const& flow,
                      bool inlet, Values const& far_faces) {
  // With periodic x, at least one lateral far-field pair supplies the state.
  auto const first = inlet ? std::string("boundary.x_min.") : far_faces.at(0);
  auto const& velocity =
      options.Read(first + "velocity", "case.open_velocity", 3);
  for (int d = 0; d < 3; ++d)
    velocity.NumberAt<double>(d);
  auto const& density =
      options.Read(inlet ? "boundary.x_max.density" : first + "density",
                   flow.reference_density);
  density.Positive();
  for (auto const& face : far_faces) {
    if (face == first)
      continue;
    auto const& other = options.Read(face + "velocity", "", 3);
    for (int d = 0; d < 3; ++d)
      if (other.NumberAt<double>(d) != velocity.NumberAt<double>(d))
        other.Fail("STL open faces must have the same velocity");
    auto const& rho = options.Read(face + "density");
    rho.Positive();
    if (rho.NumberAt<double>() != density.NumberAt<double>())
      rho.Fail("STL open faces must have the same density");
  }
}

} // namespace
void ReadPreprocessOptions(OptionReader& options) {
  auto const& type = options.Read("case.type");
  auto const& selected = FindCase(type);
  options.Set("case.kind", {selected.Kind()});
  bool const surface = selected.surface;
  if (options.Has("refinement.n_levels"))
    options.Read("refinement.n_levels")
        .Fail("remove refinement.n_levels; the level count is derived from "
              "the named regions or layout file");
  bool const refined = surface || options.Has("refinement.mode");
  if (surface) {
    if (type.words.front() == "assembly") {
      std::set<std::string> names;
      for (auto const& [key, entry] : options.Entries()) {
        if (!key.starts_with("body."))
          continue;
        auto end = key.find('.', 5);
        auto name = key.substr(5, end - 5);
        if (end == std::string::npos || name.empty() || name.front() < 'a' ||
            name.front() > 'z' ||
            name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") !=
                std::string::npos)
          entry.Fail("expected body.<name> with name matching [a-z][a-z0-9_]*");
        names.insert(name);
      }
      if (names.empty())
        type.Fail(
            "assembly requires body.<name>.stl_file and body.<name>.region");
      if (options.Has("surface.stl_file"))
        type.Fail("assembly uses body.<name>.stl_file only");
      options.Set("surface.body_names", Values(names.begin(), names.end()));
      for (auto const& name : names) {
        auto prefix = "body." + name + ".";
        auto const& region = options.Read(prefix + "region");
        if (region.words.front() != "stationary")
          region.Fail("fixed EB2 assembly requires stationary");
        auto const& path =
            options.Read(prefix + "stl_file", prefix + "stl_file");
        options.Files().Input(path.words.front());
        auto const& translation = options.Read(
            prefix + "translation", prefix + "translation", 3, {"0", "0", "0"});
        for (int axis = 0; axis < 3; ++axis)
          translation.NumberAt<double>(axis);
      }
    } else {
      options.Read("surface.stl_file", "surface.stl_file");
    }
    auto const& sub = options.Read("surface.eb_subdivisions",
                                   "surface.eb_subdivisions", 1, {"4"});
    if (options.Has("surface.eb_wall_sampling")) {
      auto const& sampling =
          options.Read("surface.eb_wall_sampling", "surface.eb_wall_sampling");
      if (sampling.Integer(0) > 1)
        sampling.Fail("expected 0 or 1");
    }
    if (options.Has("surface.eb_wall_guard")) {
      auto const& guard =
          options.Read("surface.eb_wall_guard", "surface.eb_wall_guard");
      if (guard.Integer(0) > 1)
        guard.Fail("expected 0 or 1");
    }
    int n = sub.Integer(2);
    if (n != 2 && n != 4 && n != 8)
      sub.Fail("expected 2, 4 or 8");
  }
  auto const initial = selected.read(options, type, refined);
  auto const* flow = std::get_if<VelocityInput>(&initial);
  auto const* velocity = flow ? &flow->velocity : nullptr;
  auto const& lower =
      options.Read("domain.lower_corner", "geometry.prob_lo", 3);
  auto const& upper =
      options.Read("domain.upper_corner", "geometry.prob_hi", 3);
  auto const& cells = options.Read("grid.cell_counts", "amr.n_cell", 3);
  auto const& block = options.Read("grid.max_block_size_cells", "", 0, {"32"});
  if (block.words.size() != 1 && block.words.size() != 3)
    block.Fail("expected one size or three axis sizes");
  options.Set("amr.max_grid_size", {block.words.front()});
  auto const& factors =
      options.Read("grid.blocking_factors", "", 3, {"8", "8", "8"});
  double spacing = 0;
  bool open = false;
  bool inlet = false;
  for (char axis : std::string("xyz")) {
    auto const key = std::string("boundary.") + axis;
    if (options.Has(key))
      options.Read(key).Fail("axis boundary removed. Specify " + key +
                             "_min.type and " + key + "_max.type");
  }
  bool const per_face = flow && !refined;
  Values far_faces;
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
      options.Set("amr.max_grid_size_" + suffix, {block.words[axis]});
    int const factor = factors.Integer(1, axis);
    if ((factor & (factor - 1)) || maximum % factor || count % factor)
      factors.Fail("use a power of two dividing grid.cell_counts and "
                   "grid.max_block_size_cells on " +
                   suffix);
    options.Set("amr.blocking_factor_" + suffix, {factors.words[axis]});
    auto const key = "boundary." + suffix;
    if (per_face) {
      velocity->NumberAt<double>(axis);
      options.Set(flow->velocity_prefix + suffix, {velocity->words[axis]});
      if (ReadFacePair(options, suffix, cells, count, periodic, faces,
                       has_extrapolation))
        open = true;
      continue;
    }
    auto const& boundary = options.Read(key + "_min.type");
    auto const normalize = [](std::string const& name) {
      return name == "slip_wall" ? std::string("symmetry") : name;
    };
    std::string value = normalize(boundary.words[0]);
    {
      auto const& high = options.Read(key + "_max.type");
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
      auto const& expected = std::get<RequiredFaces>(initial)[axis];
      if (value != expected)
        boundary.Fail(type.words.front() + " requires " + expected + " on " +
                      suffix);
      periodic.push_back(value == "periodic" ? "1" : "0");
      continue;
    }
    velocity->NumberAt<double>(axis);
    options.Set(flow->velocity_prefix + suffix, {velocity->words[axis]});
    if (axis == 0 && value == "velocity_inlet_density_outlet") {
      value = "inlet_outlet";
      inlet = true;
      open = true;
      if (count < 3)
        cells.Fail("x inlet/outlet needs at least 3 cells");
    } else if (axis != 0 && value == "far_field") {
      far_faces.push_back("boundary." + suffix + "_min.");
      far_faces.push_back("boundary." + suffix + "_max.");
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
      for (auto side : {"_min", "_max"}) {
        auto prefix = "sponge." + suffix + side + ".";
        auto key = prefix + "thickness_cells";
        auto strength = prefix + "maximum_strength";
        if (!options.Has(key) && !options.Has(strength))
          continue;
        auto const& thickness = options.Read(key, key);
        int size = thickness.Integer(0);
        if (size >= count ||
            (size &&
             (!inlet || (axis && value != "far_field" && value != "symmetry"))))
          thickness.Fail("use an open or mirror face with x inlet/outlet and "
                         "thickness below the axis size");
        if (options.Has(strength))
          options.Read(strength, strength).Positive();
      }
    }
    flow->write_boundary(options, suffix, value);
  }
  if (!refined && flow && flow->read_force)
    flow->read_force(options, open);
  if (surface && open)
    ReadSurfaceState(options, *flow, inlet, far_faces);
  options.Set("amr.max_level", {"0"});
  if (refined)
    ReadRefinement(options, surface, lower, upper, cells);
  options.Set("geometry.is_periodic", periodic);
  options.Report("effective boundaries" + faces.str());
  std::ostringstream derived;
  derived << "derived periodic = " << periodic[0] << ' ' << periodic[1] << ' '
          << periodic[2] << "  spacing = " << std::setprecision(17) << spacing;
  options.Report(derived.str());
}
} // namespace lbm3d::preprocess
