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

bool PathsAlias(std::string const& first, std::string const& second) {
  std::error_code error;
  auto const first_path = std::filesystem::weakly_canonical(first, error);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!error, "Cannot resolve output path " +
                                               first + ": " + error.message());
  auto const second_path = std::filesystem::weakly_canonical(second, error);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!error, "Cannot resolve output path " +
                                               second + ": " + error.message());
  return first_path == second_path;
}

} // namespace

void RunDiagnostics::LoadInput(amrex::Geometry const& output_geometry) {
  amrex::ParmParse lbm_pp("lbm3d");
  lbm_pp.query("metrics_interval", m_metrics_interval);
  lbm_pp.query("field_summary", m_field_summary);
  lbm_pp.query("timing", m_timing);
  for (std::size_t plane = 0; plane < m_sample_planes.size(); ++plane) {
    std::string const name = plane == 0 ? "sample_plane" : "sample_plane2";
    auto& request = m_sample_planes[plane];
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
  lbm_pp.query("sample_points_input", m_sample_points_input);
  lbm_pp.query("sample_points_output", m_sample_points_output);
  std::string legacy_input;
  std::string legacy_output;
  int legacy_interval = 1;
  lbm_pp.query("probe_series_input", legacy_input);
  lbm_pp.query("probe_series_output", legacy_output);
  lbm_pp.query("probe_series_interval_steps", legacy_interval);
  amrex::Vector<std::string> group_names;
  lbm_pp.queryarr("probe_groups", group_names);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_metrics_interval >= 0, "lbm3d.metrics_interval must be nonnegative.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_sample_points_input.empty() == m_sample_points_output.empty(),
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
    m_probe_groups.push_back({legacy_input,
                              legacy_output,
                              {"rho", "ux", "uy", "uz"},
                              legacy_interval,
                              true});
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
    m_probe_groups.push_back(std::move(group));
  }
  for (std::size_t i = 0; i < group_names.size(); ++i) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::count(group_names.begin(), group_names.end(), group_names[i]) == 1,
        "Duplicate probe group name: " + group_names[i]);
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !m_timing || m_metrics_interval == 0,
      "Pure-step lbm3d.timing requires lbm3d.metrics_interval=0.");
#if !LBM_ENABLE_TEST_HOOKS
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !m_timing && std::getenv("LBM_FIELD_FIFO") == nullptr,
      "Benchmark timing and LBM_FIELD_FIFO require LBM_ENABLE_TEST_HOOKS.");
#endif
  if (amrex::ParallelDescriptor::IOProcessor()) {
    std::vector<std::string> input_paths{m_sample_points_input};
    std::vector<std::string> output_paths{m_sample_points_output};
    for (auto const& plane : m_sample_planes) {
      output_paths.push_back(plane.path);
    }
    for (auto const& group : m_probe_groups) {
      input_paths.push_back(group.input);
      output_paths.push_back(group.output);
      output_paths.push_back(ProbeSeries::PartialOutputPath(group.output));
    }
    for (std::size_t index = 0; index < output_paths.size(); ++index) {
      auto const& output = output_paths[index];
      if (output.empty()) {
        continue;
      }
      for (auto const& input : input_paths) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            input.empty() || !PathsAlias(output, input),
            "Diagnostic output " + output + " overlaps input " + input);
      }
      for (std::size_t prior = 0; prior < index; ++prior) {
        auto const& earlier = output_paths[prior];
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            earlier.empty() || !PathsAlias(output, earlier),
            "Diagnostic outputs overlap: " + earlier + " and " + output);
      }
    }
  }
  if (!m_sample_points_input.empty()) {
    ValidateSamplePointsInput(m_sample_points_input, output_geometry);
  }
}

void RunDiagnostics::ValidateTimingRun(
    SolverParameters const& parameters) const {
  if (!m_timing) {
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
      !ProbeSeriesRequested(),
      "Pure-step timing requires probe series output to be disabled.");
}

void RunDiagnostics::ValidateRefinedOptions() const {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !m_field_summary && std::getenv("LBM_FIELD_FIFO") == nullptr,
      "Refined runs do not support field summaries or FIFO field streams.");
  for (std::size_t plane = 0; plane < m_sample_planes.size(); ++plane) {
    auto const& request = m_sample_planes[plane];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        request.path.empty() || request.has_position,
        std::string("Refined sample planes require lbm3d.") +
            (plane == 0 ? "sample_plane_position."
                        : "sample_plane2_position."));
  }
}

} // namespace lbm3d
