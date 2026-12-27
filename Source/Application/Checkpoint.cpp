#include <ArchiveCollectives.H>
#include <CollectiveCallback.H>
#include <FixedLevelClock.H>
#include "CheckpointBlocks.H"
#include "NativeCheckpoint.H"
#include <AMReX_ParmParse.H>
#include <OddBoundaryLinks.H>
#include "Checkpoint.H"
#include "RunDiagnostics.H"
#include "SolverInput.H"
#include <BlockArchive.H>
#include <StagedTextFile.H>
#include <CasePackage.H>
#include <CaseDefinition.H>
#include <FilePlan.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <SolverParameters.H>
#include <AMReX_BoxList.H>
#include <AMReX_Print.H>
#include <AMReX_BLProfiler.H>
#include <filesystem>
#include <chrono>
#include <charconv>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <string_view>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>

namespace lbm3d {
namespace {
namespace mpi = amrex::ParallelDescriptor;
namespace fs = std::filesystem;
std::string Text(std::string const& path) {
  amrex::Vector<char> bytes;
  mpi::ReadAndBcastFile(path, bytes);
  return std::string(bytes.data(), bytes.size() - 1);
}
std::uint64_t FileIdentity(std::string const& directory,
                           std::vector<std::string> names);
std::uint64_t StaticIdentity(std::string const& directory,
                             LoadedCasePackage const& package) {
  // The EB indexes include every block's payload checksum. The EB and
  // fluid readers verify those checksums when decoding owned records.
  std::vector<std::string> names;
  if (package.has_surfels) {
    auto suffix =
        fs::exists(directory + "/EB2/Identity") ? "/Identity" : "/Index";
    names.push_back(std::string("EB2") + suffix);
    for (int i = 0; i < LevelCount(package); ++i)
      names.push_back("Level" + std::to_string(i) + "/Surfels" + suffix);
  }
  if (!package.sponge_layout.boxes.empty()) {
    if (fs::exists(directory + "/SpongeStrength/Identity"))
      names.push_back("SpongeStrength/Identity");
    else
      for (auto const& entry : fs::directory_iterator(directory)) {
        auto name = entry.path().filename().string();
        if (name.starts_with("SpongeStrength_"))
          names.push_back(name);
      }
  }
  return FileIdentity(directory, std::move(names));
}
std::uint64_t FileIdentity(std::string const& directory,
                           std::vector<std::string> names) {
  std::sort(names.begin(), names.end());
  std::uint64_t local = 0;
  std::array<char, 65536> buffer;
  for (int i = mpi::MyProc(); i < names.size(); i += mpi::NProcs()) {
    auto hash = case_io::Digest(names[i].data(), names[i].size());
    std::ifstream input(directory + "/" + names[i], std::ios::binary);
    while (input) {
      input.read(buffer.data(), buffer.size());
      hash = case_io::Digest(buffer.data(), input.gcount(), hash);
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(input.eof() && !input.bad(),
                                     "Cannot verify static file " + names[i]);
    local ^= hash;
  }
  return case_io::GlobalXor(local);
}
std::string LevelPath(std::string const& directory, int level) {
  return directory + "/AA_" + std::to_string(level);
}
using namespace checkpoint_blocks;
char const* Backend(bool native, case_io::Driver driver) {
  return native ? "ifab" : case_io::DriverName(driver);
}
std::string Header(std::string const& metadata, int step, int levels,
                   std::vector<std::uint64_t> const& identities,
                   case_io::Driver driver, bool native) {
  std::ostringstream text;
  text.exceptions(std::ios::badbit | std::ios::failbit);
  text << (native ? native_aa::Magic : "LBM3D_RESTART_HDF5_2") << " " << step
       << " " << levels << " " << Backend(native, driver);
  text << " storage=1";
  text << '\n';
  for (auto digest : identities)
    text << digest << "\n";

  for (int i = 0; i < levels; ++i)
    text << i << " " << detail::LevelStep(step, i) << "\n";
  text << metadata;
  return text.str();
}
std::string Marker(std::string_view header) {
  return std::string(header.substr(0, header.find(' ') + 1)) +
         std::to_string(case_io::Digest(header.data(), header.size(), 0)) +
         "\n";
}

} // namespace

std::optional<int> CheckpointPlan::FirstPeriodicStep(int end) const {
  if (!Periodic())
    return std::nullopt;
  // Exclude the restored step and check the remaining range before adding.
  int const offset = m_interval - m_step % m_interval;
  if (offset > end - m_step)
    return std::nullopt;
  return m_step + offset;
}

// Probe at most two names on the I/O rank. Save still claims each directory
// exclusively, including later intervals and unplanned wall-clock stops.
void CheckpointPlan::CheckPlannedOutputs(
    StopPlan const& plan, bool wall_limit,
    DiagnosticsConfig const& diagnostics) const {
  auto const& prefix = m_prefix;
  int const interval = m_interval, start = m_step;
  if (prefix.empty() || !mpi::IOProcessor())
    return;
  auto check = [&](int step) {
    auto const path = prefix + "_" + std::to_string(step);
    if (fs::exists(fs::symlink_status(path)))
      throw std::runtime_error("Cannot create checkpoint (existing directories "
                               "are protected): " +
                               path + ". Choose a new checkpoint.prefix.");
  };

  int const end = plan.end;
  bool const known_end = plan.KnownEnd();
  // Compare only the finite set of diagnostic paths, not every step or
  // directory entry. Canonicalize the parent, never the unsuffixed prefix.
  auto const stem = fs::absolute(prefix);
  auto const parent = fs::weakly_canonical(stem.parent_path());
  auto const name = stem.filename().string() + "_";
  for (auto const& output : diagnostics.outputs) {
    auto const& file = output.resolved;
    auto const leaf = file.filename().string();
    if (file.parent_path() != parent || !leaf.starts_with(name))
      continue;
    int step = 0;
    auto const parsed = std::from_chars(leaf.data() + name.size(),
                                        leaf.data() + leaf.size(), step);
    if (parsed.ec != std::errc{} || parsed.ptr != leaf.data() + leaf.size() ||
        step < start || step > end || leaf != name + std::to_string(step))
      continue;
    if ((known_end && step == end) ||
        (interval > 0 && step > start && step % interval == 0) ||
        (wall_limit && SolverParameters::WallTimeCheckDue(start, step)))
      throw std::runtime_error("checkpoint.prefix conflicts with " +
                               output.key + " " + output.path + " at step " +
                               std::to_string(step) +
                               ". Choose distinct output paths.");
  }
  auto const first = FirstPeriodicStep(end);
  if (first)
    check(*first);
  // The first wall poll follows a complete step, even on restart.
  if (known_end && first != end && (!wall_limit || end - start <= 1))
    check(end);
}

namespace {
bool ValidKey(std::string const& key) {
  return !key.empty() &&
         key.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") ==
             std::string::npos;
}
bool ValidPayload(std::string const& text) {
  return !text.empty() &&
         text.find_first_of("\r\n\0", 0, 3) == std::string::npos;
}
} // namespace
// Each record includes both delimiters. The marker covers the exact input
// bytes.
void CheckpointPlan::ReadExtensions(std::string const& suffix) {
  std::istringstream input(suffix);
  while (input.peek() != EOF) {
    std::string line;
    if (input.get() != '\n' || !std::getline(input, line) || input.eof())
      throw std::runtime_error("Malformed checkpoint extension framing");
    auto first = line.find(' ');
    auto last = line.find(' ', first + 1);
    auto key = line.substr(0, first);
    if (!ValidKey(key) || last == std::string::npos)
      throw std::runtime_error("Malformed checkpoint extension");
    unsigned version = 0;
    auto parsed =
        std::from_chars(line.data() + first + 1, line.data() + last, version);
    auto payload = line.substr(last + 1);
    if (parsed.ec != std::errc{} || parsed.ptr != line.data() + last ||
        !version || !ValidPayload(payload))
      throw std::runtime_error("Invalid checkpoint extension " + key);
    if (!m_extensions.emplace(key, Extension{version, std::move(payload)})
             .second)
      throw std::runtime_error("Duplicate checkpoint extension " + key);
  }
}
std::string CheckpointPlan::ClaimExtension(std::string const& key,
                                           unsigned version, bool enabled,
                                           std::string const& option) {
  if (!ValidKey(key) || !version)
    throw std::logic_error("Invalid checkpoint extension registration");
  auto it = m_extensions.find(key);
  if (!enabled) {
    if (it != m_extensions.end())
      throw std::runtime_error("Checkpoint " + key + " requires " + option);
    return {};
  }
  if (it == m_extensions.end()) {
    if (Restarting())
      throw std::runtime_error(option + " missing checkpoint authorization " +
                               key + "; start a new run from the case package");
    it = m_extensions.emplace(key, Extension{version, {}}).first;
  }
  auto& ext = it->second;
  if (ext.claimed)
    throw std::logic_error("Repeated checkpoint extension registration " + key);
  if (ext.version != version)
    throw std::runtime_error("Unsupported checkpoint extension " + key +
                             " version " + std::to_string(ext.version) +
                             "; expected " + std::to_string(version));
  ext.claimed = true;
  return ext.payload;
}
void CheckpointPlan::ValidateExtensions() const {
  for (auto const& [key, ext] : m_extensions)
    if (!ext.claimed)
      throw std::runtime_error("Unknown required checkpoint extension " + key);
}
void CheckpointPlan::UpdateExtension(std::string const& key,
                                     std::string payload) {
  auto& ext = m_extensions.at(key);
  if (!ext.claimed || !ValidPayload(payload))
    throw std::logic_error("Invalid checkpoint extension update " + key);
  ext.payload = std::move(payload);
}
std::string CheckpointPlan::EncodeExtensions() const {
  std::string suffix;
  for (auto const& [key, ext] : m_extensions) {
    if (!ext.claimed || ext.payload.empty())
      throw std::logic_error("Missing checkpoint extension " + key);
    suffix += "\n" + key + " " + std::to_string(ext.version) + " " +
              ext.payload + "\n";
  }
  return suffix;
}

void CheckpointPlan::CheckWorkingDirectory(std::string const& restart,
                                           fs::path const& cwd) {
  // Before package loading, the finest possible 2:1 clock is bounded by
  // the value bits of the signed step counter (see PlanStop). Check only
  // named levels, even across gaps. Directory listing need not be allowed.
  for (int level = 0; level < detail::max_clock_levels; ++level) {
    auto const archive = LevelPath(restart, level);
    if (fs::is_symlink(archive))
      input::ProtectedInputs({}, archive)
          .Check(cwd, "Choose a working directory");
  }
}

CheckpointPlan::CheckpointPlan(std::string const& directory,
                               LoadedCasePackage const& package,
                               SolverInput const& input_options,
                               CheckpointConfig const& config,
                               DiagnosticsConfig const& diagnostics)
    : m_prefix(config.prefix), m_restart(config.restart),
      m_report_storage(diagnostics.report_storage),
      m_has_probes(diagnostics.HasProbes()), m_interval(config.interval) {
  auto const& parameters = input_options.parameters;
  auto const& driver = config.driver;
  if (!m_prefix.empty()) {
    auto check_parent = [&] {
      if (!mpi::IOProcessor())
        return;
      auto const raw = fs::absolute(m_prefix).parent_path();
      auto const parent = fs::weakly_canonical(raw);
      input::ProtectedInputs(directory, m_restart)
          .Check(parent, "Choose checkpoint.prefix in an existing directory");
      if (!fs::is_directory(raw))
        throw std::runtime_error("Choose checkpoint.prefix in an existing "
                                 "directory outside the package: " +
                                 m_prefix);
    };
    detail::CollectiveCallback(mpi::Communicator(), "checkpoint parent", 0,
                               check_parent);
#if LBM_NATIVE_AA_CHECKPOINT
    // An explicit HDF5 choice and any history authorization keep their
    // original MPIO semantics, even with the pilot build enabled.
    m_write_native = driver.empty() && !m_has_probes &&
                     !amrex::ParmParse("io").contains("hdf5_driver") &&
                     !amrex::ParmParse("surface_sampling").contains("output");
#endif
    if (!m_write_native) {
      m_write_driver = driver.empty() ? case_io::OutputDriver()
                                      : case_io::ResolveDriver(driver);
      case_io::ValidateDriver(m_write_driver);
    }
    amrex::Print() << "LBM_CHECKPOINT_DRIVER requested="
                   << (driver.empty() ? "inherit" : driver)
                   << " driver=" << Backend(m_write_native, m_write_driver)
                   << '\n';
  }
  if (m_restart.empty() && m_prefix.empty())
    return;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !diagnostics.timing,
      "Disable pure-step timing for checkpoint or restart.");
  int levels = LevelCount(package);
  std::ostringstream out;
  out << std::setprecision(17) << LBM3D::Model::kinetic << ' '
      << population_representation << " " << sizeof(Population)
      << " rho0=1 weights=v1 nu=" << parameters.nu;
  input_options.Model().AppendIdentity(out);
  // A raw AA array does not identify the method used at a refinement seam.
  // Preserve single-level V1/V2 headers byte for byte.
  if (levels > 1)
    out << " " << LBM3D::Model::refinement;
  out << " static=" << StaticIdentity(directory, package) << "\n";
  for (int i = 0; i < levels; ++i)
    out << "dt " << i << " " << LevelGeometry(package, i).CellSize(0) << "\n";
  out << Text(directory + "/Header");
  // Check the stream after the final broadcast so no rank can skip it.
  auto const failed_rank = case_io::FirstFailure(!out);
  if (failed_rank != mpi::NProcs())
    throw std::runtime_error("Cannot construct checkpoint metadata on rank " +
                             std::to_string(failed_rank));
  // All ranks validate a restart. Only the I/O rank builds future headers.
  std::string transient;
  auto& metadata = WritesState() && mpi::IOProcessor() ? m_metadata : transient;
  metadata = std::move(out).str();
  if (m_restart.empty())
    return;
  auto marker = Text(m_restart + "/Complete");
  std::istringstream input(Text(m_restart + "/Header"));
  auto const header = input.view();
  std::string magic;
  input >> magic >> m_step;
  if (magic == "LBM3D_RESTART_2")
    throw std::runtime_error(
        "MPI-IO checkpoint retired. Resume with the original solver and case "
        "package. Historical unmarked MPIO archives are not supported.");
#if LBM_NATIVE_AA_CHECKPOINT
  m_read_native = magic == native_aa::Magic;
#endif
  if (!m_read_native && magic != "LBM3D_RESTART_HDF5_2")
    throw std::runtime_error("HDF5 V2 checkpoint required. Resume HDF5 V1 "
                             "with the original solver and case package.");
  int stored_levels = 0;
  std::string stored_driver;
  input >> stored_levels >> stored_driver;
  if (!input || stored_levels != levels)
    throw std::runtime_error("Invalid HDF5 level count");
  if (stored_driver == Backend(m_read_native, m_read_driver)) {
    std::string token;
    if (!(input >> token) || token != "storage=1")
      throw std::runtime_error(
          "Unsupported historical MPIO checkpoint without storage=1");
    m_read_driver = case_io::Driver::Mpio;
  } else {
    throw std::runtime_error("Unsupported checkpoint HDF5 driver " +
                             stored_driver);
  }
  m_identities.resize(levels);
  for (auto& digest : m_identities)
    input >> digest;
  if (levels > 1 && header.find(std::string(" ") + LBM3D::Model::refinement +
                                " ") == std::string::npos)
    throw std::runtime_error(
        std::string(
            "Incompatible or incomplete checkpoint: missing or different ") +
        LBM3D::Model::refinement +
        ". For unmarked refined checkpoints use the original solver, or start "
        "from the case package.");

  // Compare the exact serialized prefix and package bytes without rebuilding
  // a second copy of the full grid description on every rank.
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      input && m_step >= 0 && m_step <= detail::MaxCoarseStep(levels),
      "Incompatible or incomplete checkpoint: invalid level clocks.");
  auto const prefix =
      Header({}, m_step, levels, m_identities, m_read_driver, m_read_native);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      marker == Marker(header) && header.starts_with(prefix) &&
          header.substr(prefix.size()).starts_with(metadata),
      "Incompatible or incomplete checkpoint: verify precision, nu, "
      "turbulence, wall.reflection, grid, "
      "boundary, package and level clocks.");
  ReadExtensions(std::string(header.substr(prefix.size() + metadata.size())));
  if (m_read_native && !m_extensions.empty())
    throw std::runtime_error("Native AA cannot authorize extension histories");
}

// Check the restored clock against the requested run before opening AA files.
void CheckpointPlan::CheckRestartArchives(
    LoadedCasePackage const& package,
    DiagnosticsConfig const& diagnostics) const {
  if (!Restarting())
    return;
  if (!m_read_native)
    case_io::ValidateDriver(m_read_driver);
  int const levels = LevelCount(package);
  for (int level = 0; level < levels; ++level) {
    auto const archive = LevelPath(m_restart, level);
    // A level moved to a different filesystem may be linked back into the
    // restart. Its physical directory is then outside the canonical root.
    // Check only the levels declared by the signed header.
    detail::CollectiveCallback(
        mpi::Communicator(), "checkpoint paths", m_step, [&] {
          if (mpi::IOProcessor() &&
              (!diagnostics.outputs.empty() || !m_prefix.empty()) &&
              fs::is_symlink(archive)) {
            input::ProtectedInputs const relocated({}, archive);
            for (auto const& output : diagnostics.outputs)
              relocated.Check(output.resolved,
                              output.key + ": choose an output");
            if (!m_prefix.empty())
              relocated.Check(
                  fs::weakly_canonical(fs::absolute(m_prefix).parent_path()),
                  "Choose checkpoint.prefix");
          }
        });
    auto const& boxes = LevelBoxes(package, level);
#if LBM_NATIVE_AA_CHECKPOINT
    if (m_read_native) {
      native_aa::Check(archive, boxes, LevelGeometry(package, level),
                       detail::LevelStep(m_step, level),
                       m_identities.at(level));
      continue;
    }
#endif
    case_io::CheckStateArchive(Storage(), archive, boxes.size(),
                               std::uint64_t(boxes.numPts()) * d3q19::ndir,
                               m_read_driver);
  }
  amrex::Print() << "LBM_RESTART path=" << m_restart << " step=" << m_step
                 << " driver=" << Backend(m_read_native, m_read_driver) << '\n';
}
std::string CheckpointPlan::Summary() const {
  std::ostringstream out;
  if (Restarting())
    out << " restart=" << m_restart << " restart_step=" << m_step
        << " read_driver=" << Backend(m_read_native, m_read_driver);
  if (!m_prefix.empty())
    out << " checkpoint=" << m_prefix
        << " write_driver=" << Backend(m_write_native, m_write_driver);
  return out.str();
}

void CheckpointPlan::Configure(CaseDefinition& definition, int level) const {
  if (m_restart.empty())
    return;
  definition.initial_condition =
      [identity = m_identities.empty() ? 0 : m_identities.at(level),
       step = static_cast<int>(detail::LevelStep(m_step, level)),
       report = m_report_storage ? std::optional{level} : std::nullopt,
       driver = m_read_driver, native = m_read_native,
       path = LevelPath(m_restart, level)](InitialStateWriter& writer) {
        writer.RestoreRaw(step, [&](DistributionFab& state) {
          return Restore(identity, state, path, writer.Geom(), step, driver,
                         report, native);
        });
      };
}
bool CheckpointWriter::Save(std::vector<LBM3D const*> const& levels,
                            RunDiagnostics& diagnostics, bool final) {
  int const step = levels.front()->Step();
  // Only a due write or run completion consumes the previous slot.
  if (!final && !Due(step, false))
    return false;
  Drain();
  // Drain can publish the last periodic step. Release its scratch on either
  // final path, reusing the allocation if the last state still needs writing.
  auto final_buffer = case_io::HostStorage<char>();
  if (final) {
    final_buffer.swap(m_archive_buffer);
    if (!Due(step, true))
      return false;
  }
  auto& buffer = final ? final_buffer : m_archive_buffer;
  BL_PROFILE("LBM.CheckpointWrite");
  double start = amrex::second();
  diagnostics.ValidateCheckpoint(levels);
  auto path = m_plan.m_prefix + "_" + std::to_string(step);
  bool const created = case_io::TryCreateArchiveDirectory(path);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      created,
      "Cannot create checkpoint (existing directories are protected): " + path);
  // Commit the diagnostic prefix before publishing the restart marker.
  // No extra communication when no groups are enabled.
  auto probes = diagnostics.PrepareCheckpoint();
  // Diagnostic prefixes and extension payloads keep synchronous publication.
  bool const standalone = !final && levels.size() == 1 &&
                          !m_plan.m_has_probes && m_plan.m_extensions.empty();
  // Every-step checkpoints have no useful inter-step overlap window.
  bool const overlap =
      standalone && !m_plan.m_write_native && m_plan.m_interval > 1;
  Publication pending{};
  std::uint64_t bytes = 0;
  amrex::Long extra_bytes = 0;
  std::vector<std::uint64_t> identities(levels.size());
  for (int i = 0; i < levels.size(); ++i) {
    AMREX_ALWAYS_ASSERT(levels[i]->Step() == detail::LevelStep(step, i));
    auto const& state = levels[i]->DistributionState();
    bytes += state.boxArray().numPts() * d3q19::ndir * sizeof(Population);
    identities[i] =
        Write(*levels[i], LevelPath(path, i), extra_bytes, buffer,
              m_plan.m_write_driver,
              m_plan.m_report_storage ? std::optional{i} : std::nullopt,
              overlap ? &pending.persistence : nullptr, m_plan.m_write_native);
  }
  mpi::ReduceLongSum(extra_bytes);
  bytes += extra_bytes;
  if (mpi::IOProcessor())
    pending.identities = std::move(identities);
  pending.path = std::move(path);
  pending.probes = std::move(probes);
  pending.step = step;
  pending.bytes = bytes;
  pending.start = start;
  if (overlap)
    m_pending = std::move(pending);
  else
    Publish(pending);
  return true;
}

CheckpointWriter::~CheckpointWriter() { Drain(); }

void CheckpointWriter::Drain() {
  if (m_pending)
    Progress(true);
}

void CheckpointWriter::Progress(bool wait) {
  auto const start = wait && m_plan.m_report_storage ? amrex::second() : 0.0;
  auto& pending = *m_pending;
  if (pending.local == Busy) {
    auto& task = pending.persistence;
    try {
      // A deferred task runs on get() at the next mandatory drain.
      if (!task.valid())
        pending.local = Failed;
      else if (wait || task.wait_for(std::chrono::seconds(0)) ==
                           std::future_status::ready)
        pending.local = task.get() ? Succeeded : Failed;
    } catch (...) {
      pending.local = Failed;
    }
  }
  // ObserverSchedule polls all ranks from the first periodic checkpoint.
  // Only a collective result may return early or retire the shared slot.
  int status = pending.local;
  mpi::ReduceIntMax(status);
  if (status == Busy)
    return;
  auto completed = std::move(pending);
  m_pending.reset();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      status == Succeeded, "Failed to persist checkpoint " + completed.path);
  Publish(completed);
  if (m_plan.m_report_storage)
    amrex::Print() << "LBM_CHECKPOINT_WAIT step=" << completed.step
                   << " seconds=" << (wait ? amrex::second() - start : 0.0)
                   << "\n";
}

int CheckpointWriter::WriteMarker(Publication const& pending) const noexcept {
  if (!mpi::IOProcessor())
    return 0;
  // Keep every fallible root-only action inside the same publication vote.
  // Deferred publication is restricted to runs without mutable extensions.
  auto const& path = pending.path;
  try {
    auto const& ids = pending.identities;
    auto const header =
        Header(m_plan.m_metadata, pending.step, static_cast<int>(ids.size()),
               ids, m_plan.m_write_driver, m_plan.m_write_native) +
        m_plan.EncodeExtensions();
#if LBM_NATIVE_AA_CHECKPOINT
    if (m_plan.m_write_native) {
      if (!pending.probes.empty() || !m_plan.m_extensions.empty())
        return 1;
      return !native_aa::Publish(path, header, Marker(header));
    }
#endif
    auto publish = [&](std::string const& name, std::string const& value) {
      // A late competing file must never be replaced, especially Complete.
      auto target = path + "/" + name;
      StagedTextFile staged;
      if (!staged.Create(target + ".tmp"))
        return false;
      staged.Stream() << value;
      return staged.Finish(target);
    };
    return (!pending.probes.empty() &&
            !publish("ProbeSegments", pending.probes)) ||
           !publish("Header", header) || !publish("Complete", Marker(header));
  } catch (std::exception const& error) {
    std::fprintf(stderr, "Checkpoint publication %s: %s\n", path.c_str(),
                 error.what());
  } catch (...) {
    std::fprintf(stderr, "Checkpoint publication %s: unknown exception\n",
                 path.c_str());
  }
  return 1;
}

void CheckpointWriter::Publish(Publication const& pending) {
  int error = WriteMarker(pending);
  mpi::ReduceIntMax(error);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!error, "Failed to publish checkpoint " +
                                               pending.path);
  m_last = pending.step;
  amrex::Print() << "LBM_CHECKPOINT path=" << pending.path
                 << " step=" << pending.step
                 << " format=" << (m_plan.m_write_native ? "ifab" : "hdf5")
                 << " driver="
                 << Backend(m_plan.m_write_native, m_plan.m_write_driver)
                 << " bytes=" << pending.bytes
                 << " seconds=" << amrex::second() - pending.start << '\n';
}
} // namespace lbm3d
