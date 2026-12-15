#include "ScientificOutput.H"
#include "RunDiagnostics.H"

#include "DiagnosticOptions.H"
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

int PlaneIndexAtPosition(amrex::Geometry const& geometry, int axis,
                         double position, std::string const& name) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(position),
                                   name + " must be finite.");
  auto const& domain = geometry.Domain();
  double const offset =
      (position - geometry.ProbLo(axis)) / geometry.CellSize(axis);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      offset >= 0.0 && offset < domain.length(axis),
      name + " must lie inside the physical domain.");
  return domain.smallEnd(axis) + static_cast<int>(offset);
}

// Direct AMReX callers may also request legacy point samples and parallel
// VTK pieces. Keep that surface separate from the user configuration.
input::FilePlan InternalFiles(DiagnosticsConfig const& config) {
  input::FilePlan files;
  files.Input(config.sample_points_input);
  files.Output("lbm3d.sample_points_output", config.sample_points_output,
               "sample point output");
  DeclareField(files, "lbm3d.volume_path", config.volume_path);
  auto vtk = [&](std::string const& key, std::string const& path, bool plane) {
    files.Output(key, path, "VTK output");
    if (plane)
      files.Output(key, path + ".tmp", "VTK output");
    auto const file = std::filesystem::path(path);
    for (int rank = 0; rank < amrex::ParallelDescriptor::NProcs(); ++rank) {
      auto const name = file.stem().string() + (plane ? "_" : "_rank") +
                        std::to_string(rank) + (plane ? ".vtu" : ".vtp");
      files.Output(key, (file.parent_path() / name).string(), "VTK piece");
    }
  };
  if (config.surface_path.ends_with(".pvtp"))
    vtk("lbm3d.surfel_density_path", config.surface_path, false);
  else
    DeclareField(files, "lbm3d.surfel_density_path", config.surface_path);
  for (std::size_t n = 0; n < config.sample_planes.size(); ++n) {
    auto const& path = config.sample_planes[n].path;
    auto const key =
        n == 0 ? "lbm3d.sample_plane_path" : "lbm3d.sample_plane2_path";
    if (path.ends_with(".pvtu"))
      vtk(key, path, true);
    else
      DeclareField(files, key, path);
  }
  for (auto const& group : config.probe_groups) {
    auto const key = group.legacy_output
                         ? "lbm3d.probe_series_output"
                         : "lbm3d.probe." + group.name + ".output";
    DeclareProbe(files, key, group.input, group.output);
  }
  return files;
}

} // namespace

DiagnosticsConfig::DiagnosticsConfig(
    amrex::Geometry const& output_geometry,
    std::vector<input::OutputFile> const* user_outputs) {
  amrex::ParmParse lbm_pp("lbm3d");
  lbm_pp.query("volume_path", volume_path);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(volume_path.empty() ||
                                       IsScientificOutput(volume_path),
                                   "lbm3d.volume_path requires .xdmf or .h5");
  lbm_pp.query("metrics_interval", metrics_interval);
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
  std::string legacy_input;
  std::string legacy_output;
  int legacy_interval = 1;
  lbm_pp.query("probe_series_input", legacy_input);
  lbm_pp.query("probe_series_output", legacy_output);
  lbm_pp.query("probe_series_interval_steps", legacy_interval);
  amrex::Vector<std::string> group_names;
  lbm_pp.queryarr("probe_groups", group_names);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      metrics_interval >= 0, "lbm3d.metrics_interval must be nonnegative.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      sample_points_input.empty() == sample_points_output.empty(),
      "lbm3d.sample_points_input and sample_points_output must be set "
      "together.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      legacy_input.empty() == legacy_output.empty(),
      "lbm3d.probe_series_input and probe_series_output must be set together.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      legacy_interval >= 1,
      "lbm3d.probe_series_interval_steps must be at least 1.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      group_names.empty() || legacy_input.empty(),
      "lbm3d.probe_groups cannot be combined with probe_series_input.");
  if (!legacy_input.empty()) {
    probe_groups.push_back({legacy_input,
                            legacy_output,
                            {"rho", "ux", "uy", "uz"},
                            legacy_interval,
                            true,
                            "legacy"});
  }
  for (auto const& name : group_names) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        ValidProbeName(name),
        "Probe group names must contain only letters, digits, or underscores.");
    amrex::ParmParse group_pp("lbm3d.probe." + name);
    ProbeGroupRequest group;
    group.name = name;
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
      !timing || metrics_interval == 0,
      "Pure-step lbm3d.timing requires lbm3d.metrics_interval=0.");
#if !LBM_ENABLE_TEST_HOOKS
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !timing && std::getenv("LBM_FIELD_FIFO") == nullptr,
      "Benchmark timing and LBM_FIELD_FIFO require LBM_ENABLE_TEST_HOOKS.");
#endif
  lbm_pp.query("surfel_density_path", surface_path);
  auto const& surface = surface_path;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      surface.empty() || IsScientificOutput(surface) ||
          std::filesystem::path(surface).extension() == ".pvtp",
      "lbm3d.surfel_density_path must end in .pvtp, .xdmf or .h5.");
  needs_mask = !probe_groups.empty() || !sample_points_input.empty() ||
               !surface.empty() || !volume_path.empty();
  for (auto const& plane : sample_planes)
    needs_mask |= IsScientificOutput(plane.path);
  if (lbm_pp.query("series_interval_steps", series_interval)) {
    bool has_fields = IsScientificOutput(surface) || !volume_path.empty();
    for (auto const& plane : sample_planes)
      has_fields |= IsScientificOutput(plane.path);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        series_interval > 0 && has_fields && !timing,
        "lbm3d.series_interval_steps requires a positive interval, an XDMF "
        "field and timing disabled.");
  }
  if (amrex::ParallelDescriptor::IOProcessor()) {
    try {
      if (user_outputs) {
        outputs = *user_outputs;
      } else {
        // Direct callers retain per-format overwrite rules outside both inputs.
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
  if (!sample_points_input.empty()) {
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
