#include "InputSession.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace lbm3d::input {
namespace {

namespace fs = std::filesystem;

// Installed packages already carry a SHA256SUMS manifest. Record its
// declaration for traceability. Verifying the bundle remains a deployment step.
std::string ProgramRecord() {
  std::error_code error;
  auto binary = fs::read_symlink("/proc/self/exe", error);
  if (error)
    return {};
  std::string result = "# program=" + binary.string();
  auto root = binary.parent_path().parent_path();
  if (root.filename() == "verification")
    root = root.parent_path();
  auto const file = root / "SHA256SUMS";
  if (binary.parent_path().filename() == "bin" &&
      fs::is_regular_file(file, error)) {
    auto const entry = "  ./" + binary.lexically_relative(root).string();
    std::ifstream manifest(file);
    for (std::string line; std::getline(manifest, line);) {
      if (line.size() == 64 + entry.size() && line.ends_with(entry) &&
          line.find_first_not_of("0123456789abcdef") == 64) {
        result += " manifest_sha256=" + line.substr(0, 64);
        break;
      }
    }
  }
  return result + "\n";
}

void CheckOutputPaths(std::string const& path, Settings const& parameters) {
  auto const directory =
      fs::weakly_canonical(fs::absolute(parameters.at("package.path").front()));
  for (auto const& [name, values] : parameters) {
    bool const field_output = name == "lbm3d.sample_plane_path" ||
                              name == "lbm3d.sample_plane2_path" ||
                              name == "lbm3d.surfel_density_path" ||
                              name == "lbm3d.volume_path";
    if (!field_output &&
        !(name.starts_with("lbm3d.probe.") && name.ends_with(".output")))
      continue;
    Values outputs{values.front()};
    if (field_output && !values.front().ends_with(".csv")) {
      auto file = fs::path(values.front());
      auto const xml = file.replace_extension(".xdmf").string();
      outputs = {xml, xml + ".tmp", file.replace_extension(".h5").string()};
    } else {
      outputs.push_back(values.front() + ".partial");
    }
    for (auto const& output : outputs) {
      auto const file = fs::weakly_canonical(fs::absolute(output));
      auto const relative = file.lexically_relative(directory);
      if ((!relative.empty() && *relative.begin() != "..") ||
          !fs::is_directory(file.parent_path()) || fs::exists(file) ||
          fs::is_symlink(output))
        throw std::runtime_error(
            path +
            (field_output ? " choose a new plane output, surface or volume"
                          : " choose a new probe output") +
            " outside the package in an existing directory: " + output);
    }
  }
}

} // namespace

InputSession::InputSession(int& argc, char**& argv, Stage stage) {
  std::string const mode = argc > 1 ? argv[1] : "";
  m_check = mode == "--check-config";
  m_enabled = m_check || mode == "--config";
  if (!m_enabled) {
    amrex::Initialize(argc, argv);
    return;
  }
  std::string const path = argc == 3 ? argv[2] : "";
  Configuration config;
  // AMReX must see only the validated parameters, before geometry setup.
  int count = 1;
  char* arguments[] = {argv[0], nullptr};
  char** program = arguments;
  amrex::Initialize(count, program, [&] {
    try {
      if (path.empty())
        throw std::runtime_error("expected " + mode +
                                 " FILE without overrides");
      amrex::Vector<char> contents;
      amrex::ParallelDescriptor::ReadAndBcastFile(path, contents);
      // AMReX adds one terminator. Preserve embedded NULs for validation.
      if (contents.empty())
        throw std::runtime_error("cannot read " + path);
      config =
          Parse(path, std::string(contents.data(), contents.size() - 1), stage);
      amrex::ParmParse pp;
      // Grow the GPU pool on demand. A normal solve respects an explicit
      // AMReX reservation. Preflight and the fixed T16 window request zero.
      constexpr char arena_key[] = "amrex.the_arena_init_size";
      if (stage == Stage::Solve && !config.parameters.count(arena_key) &&
          (m_check || (!std::getenv("AMREX_THE_ARENA_INIT_SIZE") &&
                       !pp.contains(arena_key))))
        pp.add(arena_key, 0);
      for (auto const& [name, values] : config.parameters)
        pp.addarr(name, values);
    } catch (std::exception const& error) {
      amrex::Abort(error.what());
    }
  });
  if (!amrex::ParallelDescriptor::IOProcessor())
    return;
  try {
    if (stage == Stage::Solve) {
      CheckOutputPaths(path, config.parameters);
    } else {
      auto const& directory = config.parameters.at("package.path").front();
      if (fs::exists(directory) || fs::is_symlink(directory))
        throw std::runtime_error(
            path + " package.directory must be a new directory: " + directory);
    }
    std::string const label = stage == Stage::Solve ? "solve" : "preprocess";
    std::ostringstream header;
    header << "# LBM3D " << LBM_VERSION << " stage=" << label
           << " ranks=" << amrex::ParallelDescriptor::NProcs()
           << " input=" << path << " cwd=" << fs::current_path() << '\n'
           << (config.parameters.count("lbm3d.timing") ? "" : ProgramRecord())
           << config.summary;
    if (stage == Stage::Solve && !config.parameters.count("lbm3d.timing")) {
      amrex::Long initial_bytes = 0;
      amrex::ParmParse("amrex").get("the_arena_init_size", initial_bytes);
      header << "# gpu_arena initial_bytes=" << initial_bytes << '\n';
    }
    // T16 retains its replay inputs and captures stdout. Keep the timed
    // run directory free of files other than the launcher log.
    if (!m_check && !config.parameters.count("lbm3d.timing")) {
      auto const stamp =
          std::chrono::system_clock::now().time_since_epoch().count();
      auto const filename =
          "lbm3d-" + label + "-" + std::to_string(stamp) + ".inputs";
      m_record.reset(std::fopen(filename.c_str(), "wx"));
      if (!m_record)
        throw std::runtime_error("cannot create " + filename +
                                 " in working directory");
      amrex::Print() << "LBM_CONFIG record=" << filename << '\n';
    }
    Report(header.str());
  } catch (std::exception const& error) {
    amrex::Abort(error.what());
  }
}

void InputSession::Report(std::string const& message) const {
  if (!m_enabled || !amrex::ParallelDescriptor::IOProcessor())
    return;
  amrex::Print() << message << '\n';
  if (m_record && (std::fprintf(m_record.get(), "%s\n", message.c_str()) < 0 ||
                   std::fflush(m_record.get()) != 0))
    amrex::Abort("cannot write effective configuration record");
}

void InputSession::Finish(RunResult const& result) const {
  std::ostringstream summary;
  summary << std::setprecision(17) << "# completed step=" << result.step
          << " time=" << result.time << " stop=" << result.reason;
  Report(summary.str());
}
} // namespace lbm3d::input
