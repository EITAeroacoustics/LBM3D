#include "RunDiagnostics.H"

#include "DiagnosticOptions.H"
#include "PointLayout.H"
#include "SamplePoints.H"
#include "SolverParameters.H"

#include <AMReX.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <exception>
#include <utility>
#include <vector>

namespace lbm3d {
namespace {

bool LinearInterpolation(amrex::ParmParse& pp, std::string const& key,
                         std::string const& prefix) {
  amrex::Vector<std::string> mode;
  if (!pp.queryarr(key.c_str(), mode))
    return true;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      mode.size() == 1 && ValidPointInterpolation(mode.front()),
      prefix + "." + key + " expects cell or linear.");
  return mode.front() == "linear";
}

int PlaneIndexAtPosition(amrex::Geometry const& geometry, int axis,
                         double position, std::string const& name) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(position),
                                   name + " must be finite.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      sample_point_detail::ContainsCoordinate(geometry, axis, position),
      name + " must lie inside the physical domain.");
  return sample_point_detail::ContainingCell(geometry, axis, position);
}

input::FilePlan InternalFiles(DiagnosticsConfig const& config) {
  input::FilePlan files;
  files.Input(config.sample_points_input);
  files.Output("lbm3d.sample_points_output", config.sample_points_output,
               "sample point output");
  DeclareVolume(files, "lbm3d.volume_path", config.volume);
  DeclareField(files, "lbm3d.surfel_density_path", config.surface_path);
  DeclareField(files, "lbm3d.wall_path", config.wall_path);
  for (std::size_t n = 0; n < config.sample_planes.size(); ++n) {
    auto const& path = config.sample_planes[n].path;
    auto const key =
        n == 0 ? "lbm3d.sample_plane_path" : "lbm3d.sample_plane2_path";
    DeclareField(files, key, path);
  }
  for (auto const& group : config.probe_groups) {
    auto const key = "lbm3d.probe." + group.name + ".output";
    DeclareProbe(files, key, group.input, group.output);
  }
  return files;
}

} // namespace

bool DiagnosticsConfig::HasGridFields() const {
  return !volume.prefix.empty() ||
         std::any_of(sample_planes.begin(), sample_planes.end(),
                     [](auto const& plane) { return !plane.path.empty(); });
}

DiagnosticsConfig::DiagnosticsConfig(
    amrex::Geometry const& output_geometry,
    std::vector<input::OutputFile> const* user_outputs) {
  amrex::ParmParse lbm_pp("lbm3d");
  lbm_pp.query("volume_path", volume.prefix);
  std::string format;
  if (lbm_pp.query("volume_format", format)) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !volume.prefix.empty() && lbm_pp.countval("volume_format") == 1,
        "volume.format requires a volume.output and one format.");
    volume.format = ParseVolumeFormat(format);
  }
  if (lbm_pp.query("volume_max_staging_mib", volume.max_staging_mib))
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        volume.format != VolumeFormat::Xdmf && volume.max_staging_mib > 0 &&
            lbm_pp.countval("volume_max_staging_mib") == 1,
        "volume.max_staging_mib requires plotfile or cgns and a positive "
        "integer.");

  lbm_pp.query("metrics_interval", metrics_interval);
  int balance = 0;
  lbm_pp.query("open_mass_balance", balance);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(balance == 0 || balance == 1,
                                   "log.open_mass_balance requires 0 or 1.");
  open_mass_balance = balance == 1;
  lbm_pp.query("wall_interval", wall_interval);
  lbm_pp.query("planar_profile_interval", planar_profile_interval);
  lbm_pp.query("field_summary", field_summary);
  lbm_pp.query("timing", timing);
  lbm_pp.query("mpi_profile", mpi_profile);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !mpi_profile || timing, "lbm3d.mpi_profile requires lbm3d.timing=1.");
  for (std::size_t plane = 0; plane < sample_planes.size(); ++plane) {
    std::string const name = plane == 0 ? "sample_plane" : "sample_plane2";
    auto& request = sample_planes[plane];
    lbm_pp.query(name + "_path", request.path);
    lbm_pp.query(name + "_axis", request.axis);
    lbm_pp.query(name + "_index", request.index);
    double position = 0.0;
    request.has_position = lbm_pp.query(name + "_position", position);
    if (request.path.empty()) {
      continue;
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(request.axis >= 0 && request.axis < 3,
                                     "lbm3d." + name +
                                         "_axis must be 0, 1, or 2.");

    if (request.has_position) {
      request.index =
          PlaneIndexAtPosition(output_geometry, request.axis, position,
                               "lbm3d." + name + "_position");
    } else {
      auto const& domain = output_geometry.Domain();
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          request.index >= domain.smallEnd(request.axis) &&
              request.index <= domain.bigEnd(request.axis),
          "lbm3d." + name + "_index lies outside the domain.");
    }
  }
  lbm_pp.query("sample_points_input", sample_points_input);
  lbm_pp.query("sample_points_output", sample_points_output);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !lbm_pp.contains("sample_points_interpolation") ||
          !sample_points_input.empty(),
      "lbm3d.sample_points_interpolation requires sample_points_input.");
  sample_points_linear =
      !sample_points_input.empty() &&
      LinearInterpolation(lbm_pp, "sample_points_interpolation", "lbm3d");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !lbm_pp.contains("probe_series_input") &&
          !lbm_pp.contains("probe_series_output") &&
          !lbm_pp.contains("probe_series_interval_steps"),
      "lbm3d.probe_series_* was removed. Use lbm3d.probe_groups and "
      "lbm3d.probe.<name> settings.");
  amrex::Vector<std::string> group_names;
  lbm_pp.queryarr("probe_groups", group_names);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      metrics_interval >= 0, "lbm3d.metrics_interval must be nonnegative.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      sample_points_input.empty() == sample_points_output.empty(),
      "lbm3d.sample_points_input and sample_points_output must be set "
      "together.");
  for (auto const& name : group_names) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        ValidProbeName(name),
        "Probe group names must contain only letters, digits, or underscores.");
    auto const prefix = "lbm3d.probe." + name;
    amrex::ParmParse group_pp(prefix);
    ProbeGroupRequest group;
    group.name = name;
    group.linear = LinearInterpolation(group_pp, "interpolation", prefix);
    group_pp.query("input", group.input);
    group_pp.query("output", group.output);
    amrex::Vector<std::string> fields;
    group_pp.queryarr("fields", fields);
    group.fields.assign(fields.begin(), fields.end());
    group_pp.query("interval_steps", group.interval_steps);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !group.input.empty() && !group.output.empty() &&
            !group.fields.empty() && group.interval_steps >= 1,
        "Probe group " + name +
            " requires input, output, fields and interval_steps>=1.");
    for (auto const& field : group.fields) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          ValidProbeField(field) &&
              std::count(group.fields.begin(), group.fields.end(), field) == 1,
          "Probe group " + name +
              " has an unknown or duplicate field: " + field);
    }
    probe_groups.push_back(std::move(group));
  }
  for (std::size_t i = 0; i < group_names.size(); ++i) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::count(group_names.begin(), group_names.end(), group_names[i]) == 1,
        "Duplicate probe group name: " + group_names[i]);
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      planar_profile_interval >= 0 && (!timing || planar_profile_interval == 0),
      "lbm3d.planar_profile_interval must be nonnegative and zero for pure "
      "timing.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      wall_interval >= 0 && (!timing || wall_interval == 0),
      "lbm3d.wall_interval must be nonnegative and zero for pure timing.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !timing || metrics_interval == 0,
      "Pure-step lbm3d.timing requires lbm3d.metrics_interval=0.");
#if !LBM_ENABLE_TEST_HOOKS
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !timing && std::getenv("LBM_FIELD_FIFO") == nullptr,
      "Benchmark timing and LBM_FIELD_FIFO require LBM_ENABLE_TEST_HOOKS.");
#endif
  lbm_pp.query("surfel_density_path", surface_path);
  lbm_pp.query("wall_path", wall_path);
  bool const has_fields = HasScientificFields();
  needs_mask =
      has_fields || !probe_groups.empty() || !sample_points_input.empty();
  if (lbm_pp.query("series_interval_steps", series_interval)) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(series_interval > 0 && has_fields &&
                                         !timing,
                                     "lbm3d.series_interval_steps requires a "
                                     "positive interval, a scientific "
                                     "field and timing disabled.");
  }
  if (amrex::ParallelDescriptor::IOProcessor()) {
    try {
      if (user_outputs) {
        outputs = *user_outputs;
      } else {
        // Direct callers use the same prefix and protected input checks.
        outputs = InternalFiles(*this).Resolve();
        if (!outputs.empty()) {
          namespace fs = std::filesystem;
          std::string package, restart;
          amrex::ParmParse("package").query("path", package);
          amrex::ParmParse("restart").query("path", restart);
          input::ProtectedInputs const roots(package, restart);
          for (auto const& output : outputs) {
            roots.Check(output.resolved, output.key + ": choose an output");
            // A hard link can name an input inode outside its tree. A
            // dangling symlink may also redirect the first write into it.
            auto const status = fs::symlink_status(output.path);
            if (fs::exists(status) && (!fs::is_regular_file(status) ||
                                       fs::hard_link_count(output.path) != 1))
              throw std::runtime_error(output.key +
                                       ": expected a new file or a regular "
                                       "file with one link: " +
                                       output.path);
          }
        }
      }
    } catch (std::exception const& error) {
      amrex::Abort(error.what());
    }
  }
  // Linear support also needs the partition and EB mask in Prepare().
  if (!sample_points_input.empty() && !sample_points_linear) {
    ValidateSamplePointsInput(sample_points_input, output_geometry);
  }
}

void DiagnosticsConfig::ValidateTimingRun(
    SolverParameters const& parameters) const {
  if (!timing) {
    return;
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      parameters.wall_time_limit_s == 0.0,
      "Pure-step timing requires lbm3d.wall_time_limit_s=0.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      parameters.progress_interval >= timing_end_step,
      "Pure-step timing requires lbm3d.progress_interval>=" +
          std::to_string(timing_end_step) + ".");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !HasProbes(),
      "Pure-step timing requires probe series output to be disabled.");
}

void DiagnosticsConfig::ValidateRefinedOptions() const {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !field_summary && std::getenv("LBM_FIELD_FIFO") == nullptr,
      "Refined runs do not support field summaries or FIFO field streams.");
  for (std::size_t plane = 0; plane < sample_planes.size(); ++plane) {
    auto const& request = sample_planes[plane];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        request.path.empty() || request.has_position,
        std::string("Refined sample planes require lbm3d.") +
            (plane == 0 ? "sample_plane_position."
                        : "sample_plane2_position."));
  }
}

} // namespace lbm3d
