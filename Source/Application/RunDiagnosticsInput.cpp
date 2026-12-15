#include "ScientificOutput.H"
#include "RunDiagnostics.H"

#include "ProbeSeries.H"
#include "SamplePoints.H"
#include "SolverParameters.H"

#include <AMReX.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <string>
#include <system_error>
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

std::filesystem::path DiagnosticPath(std::string const& path) {
  // A relative path with no existing prefix can stay relative after
  // weakly_canonical. Resolve it against the working directory first.
  auto const absolute = std::filesystem::absolute(path);
  std::error_code error;
  auto const resolved = std::filesystem::weakly_canonical(absolute, error);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!error, "Cannot resolve diagnostic path " +
                                               path + ": " + error.message());
  return resolved;
}

} // namespace

std::string DiagnosticsConfig::OutputKey(std::string const& path) const {
  for (auto const& group : probe_groups)
    if (group.output == path)
      return group.legacy_output ? "lbm3d.probe_series_output"
                                 : "probe." + group.name + ".output_file";
  return "diagnostic output";
}

DiagnosticsConfig::DiagnosticsConfig(amrex::Geometry const& output_geometry) {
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
        !name.empty() && std::all_of(name.begin(), name.end(),
                                     [](unsigned char character) {
                                       return std::isalnum(character) ||
                                              character == '_';
                                     }),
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
          (field == "rho" || field == "ux" || field == "uy" || field == "uz") &&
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
    std::vector<std::string> input_paths{sample_points_input};

    output_paths.push_back(sample_points_output);
    if (!volume_path.empty())
      AddScientificPaths(volume_path, output_paths);
    if (IsScientificOutput(surface))
      AddScientificPaths(surface, output_paths);
    else if (!surface.empty())
      output_paths.push_back(surface);
    for (auto const& plane : sample_planes) {
      if (IsScientificOutput(plane.path)) {
        AddScientificPaths(plane.path, output_paths);
        continue;
      }
      output_paths.push_back(plane.path);
      std::filesystem::path file(plane.path);
      if (file.extension() == ".csv")
        output_paths.push_back(plane.path + ".partial");
      if (file.extension() == ".pvtu") {
        output_paths.push_back(plane.path + ".tmp");
        for (int rank = 0; rank < amrex::ParallelDescriptor::NProcs(); ++rank)
          output_paths.push_back(
              (file.parent_path() /
               (file.stem().string() + "_" + std::to_string(rank) + ".vtu"))
                  .string());
      }
    }
    for (auto const& group : probe_groups) {
      input_paths.push_back(group.input);
      output_paths.push_back(group.output);
      output_paths.push_back(ProbeSeries::PartialOutputPath(group.output));
    }
    std::map<std::filesystem::path, std::string> inputs, outputs;
    for (auto const& input : input_paths) {
      if (!input.empty())
        inputs.emplace(DiagnosticPath(input), input);
    }
    for (auto const& output : output_paths) {
      if (output.empty())
        continue;
      auto const path = DiagnosticPath(output);
      if (auto input = inputs.find(path); input != inputs.end()) {
        amrex::Abort("Diagnostic output " + output + " overlaps input " +
                     input->second);
      }
      auto const [previous, inserted] = outputs.emplace(path, output);
      if (!inserted) {
        amrex::Abort("Diagnostic outputs overlap: " + previous->second +
                     " and " + output);
      }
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
