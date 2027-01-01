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

} // namespace

void InputSession::Configure(int argc, char** argv, Stage stage,
                             ReadOptions extra,
                             CheckRestartLocation check_restart_location) {
  std::string const mode = argc > 1 ? argv[1] : "";
  m_check = mode == "--check-config";
  m_enabled = true;
  std::string const path = argc == 3 ? argv[2] : "";
  Configuration config;
  // AMReX must see only the validated parameters, before geometry setup.
  int count = 1;
  char* arguments[] = {argv[0], nullptr};
  char** program = arguments;
  amrex::Initialize(count, program, [&] {
    try {
      if ((!m_check && mode != "--config") || path.empty()) {
        if (amrex::ParallelDescriptor::IOProcessor()) {
          std::fprintf(stderr, "exaflow input error: expected --config FILE or "
                               "--check-config FILE without overrides\n");
          std::fflush(stderr);
        }
        amrex::ParallelDescriptor::Abort(EXIT_FAILURE, false);
      }
      amrex::Vector<char> contents;
      amrex::ParallelDescriptor::ReadAndBcastFile(path, contents);
      // AMReX adds one terminator. Preserve embedded NULs for validation.
      if (contents.empty())
        throw std::runtime_error("cannot read " + path);
      config = Parse(path, std::string(contents.data(), contents.size() - 1),
                     stage, extra);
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
      auto const restart = config.parameters.find("restart.path");
      ProtectedInputs const roots(
          config.parameters.at("package.path").front(),
          restart == config.parameters.end() ? "" : restart->second.front());
      // A real run writes its effective configuration here. Check the same
      // destination in preflight, even when no diagnostic has been selected.
      if (!config.parameters.count("lbm3d.timing")) {
        auto const cwd = fs::current_path();
        roots.Check(cwd, "Choose a working directory");
        if (restart != config.parameters.end() && check_restart_location)
          check_restart_location(restart->second.front(), cwd);
      }
      m_outputs = config.files.Resolve(roots);
    } else {
      auto const& directory = config.parameters.at("package.path").front();
      if (fs::exists(directory) || fs::is_symlink(directory))
        throw std::runtime_error(
            path + " package.directory must be a new directory: " + directory);
    }
    std::string const label = stage == Stage::Solve ? "solve" : "preprocess";
    std::ostringstream header;
    header << "# exaflow " << LBM_VERSION << " stage=" << label
           << " ranks=" << amrex::ParallelDescriptor::NProcs()
           << " input=" << path << " cwd=" << fs::current_path() << '\n'
           << "# numerical_core=LBM3D\n"
           << (config.parameters.count("lbm3d.timing") ? "" : ProgramRecord())
           << config.summary;
    if (stage == Stage::Solve && !config.parameters.count("lbm3d.timing")) {
#ifdef AMREX_USE_GPU
      amrex::Long initial_bytes = 0;
      amrex::ParmParse("amrex").get("the_arena_init_size", initial_bytes);
      header << "# solver_backend=cuda\n"
             << "# gpu_arena initial_bytes=" << initial_bytes << '\n';
#else
      header << "# solver_backend=cpu\n";
#endif
    }
    // T16 retains its replay inputs and captures stdout. Keep the timed
    // run directory free of files other than the launcher log.
    if (!m_check && !config.parameters.count("lbm3d.timing")) {
      auto const stamp =
          std::chrono::system_clock::now().time_since_epoch().count();
      auto const filename =
          "exaflow-" + label + "-" + std::to_string(stamp) + ".inputs";
      m_record.reset(std::fopen(filename.c_str(), "wx"));
      if (!m_record)
        throw std::runtime_error("cannot create " + filename +
                                 " in working directory");
      amrex::Print() << "LBM_CONFIG record=" << filename << '\n';
    }
    Report(header.str());
  } catch (std::exception const& error) {
    // A file error may mean the working directory itself is a protected
    // input. Abort the whole job without writing a backtrace into that tree.
    std::fprintf(stderr, "exaflow input error: %s\n", error.what());
    std::fflush(stderr);
    amrex::ParallelDescriptor::Abort(EXIT_FAILURE, false);
  }
}

void InputSession::WriteRecord(std::string const& message, bool final) const {
  if (!m_enabled || !amrex::ParallelDescriptor::IOProcessor())
    return;
  if (m_record && (std::fprintf(m_record.get(), "%s\n", message.c_str()) < 0 ||
                   std::fflush(m_record.get()) != 0))
    amrex::Abort("cannot write effective configuration record");
  // Observe delayed I/O errors before reporting success or finalizing MPI.
  if (final && m_record && std::fclose(m_record.release()) != 0)
    amrex::Abort("cannot close effective configuration record");
  amrex::Print() << message << '\n';
}

void InputSession::Report(std::string const& message) const {
  WriteRecord(message, false);
}

void InputSession::FinishPackage(std::string const& directory) const {
  WriteRecord("# completed package=" + directory, true);
}

void InputSession::Finish(RunResult const& result) const {
  std::ostringstream summary;
  summary << std::setprecision(17) << "# completed step=" << result.step
          << " time=" << result.time << " stop=" << result.reason;
  WriteRecord(summary.str(), true);
}
} // namespace lbm3d::input
