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
#include <PhysicalStateDiagnostics.H>
#include <SolverParameters.H>
#include <AMReX_BoxList.H>
#include <AMReX_Print.H>
#include <AMReX_BLProfiler.H>
#include <filesystem>
#include <charconv>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <limits>
#include <cmath>
#include <cstring>

namespace lbm3d {
namespace {
namespace mpi = amrex::ParallelDescriptor;
namespace fs = std::filesystem;
using case_io::StateDriver;
char const* CheckpointDriverName(StateDriver driver) {
  // V1 has an external index and always uses the MPIO file driver.
  return driver == StateDriver::Subfiling ? "subfiling" : "mpio";
}
StateDriver ParseCheckpointDriver(std::string const& name) {
  if (name == "mpio")
    return StateDriver::Mpio;
  if (name == "subfiling")
    return StateDriver::Subfiling;
  throw std::runtime_error("Expected HDF5 driver mpio or subfiling");
}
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
  std::uint64_t local = 0, global = 0;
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
  BL_MPI_REQUIRE(MPI_Allreduce(&local, &global, 1, MPI_UINT64_T, MPI_BXOR,
                               mpi::Communicator()));
  return global;
}
std::string LevelPath(std::string const& directory, int level) {
  return directory + "/AA_" + std::to_string(level);
}
// On odd completed steps an incoming population at a physical boundary
// may have no valid slot in its owning FAB. In particular x extrapolation
// precedes fine-to-coarse restriction. Replaying it with the restricted
// donor would change the trajectory. Preserve only these off-box links.
struct Segment {
  amrex::Box box;
  int component;
  amrex::Long offset;
};
struct BoundaryLinks {
  int id;
  std::vector<Segment> segments;
  amrex::Long count = 0;
  std::string data;
  BoundaryLinks(int index, amrex::Box const& box, amrex::Geometry const& geom,
                int step)
      : id(index) {
    if (step % 2 != 0)
      detail::VisitOddBoundaryLinks(box, geom,
                                    [&](amrex::Box const& region, int slot) {
                                      segments.push_back({region, slot, count});
                                      count += region.numPts();
                                    });
  }
  void Apply(DistributionFab& state) const {
    amrex::Gpu::DeviceVector<Population> incoming(count);
    amrex::Gpu::htod_memcpy(incoming.data(), data.data(), data.size());
    for (auto const& segment : segments)
      state[id].copyFromMem<amrex::RunOn::Device>(
          segment.box, segment.component, 1, incoming.data() + segment.offset);
    amrex::Gpu::streamSynchronize();
  }
};
case_io::BlockBytes Sizes(DistributionFab const& state,
                          amrex::Geometry const& geom, int step) {
  return [&state, &geom, step](int id) {
    auto box = state.boxArray()[id];
    return (box.numPts() * d3q19::ndir +
            BoundaryLinks(id, box, geom, step).count) *
           sizeof(Population);
  };
}
void CheckRaw(std::string const& data) {
  for (std::size_t offset = 0; offset < data.size();
       offset += sizeof(Population)) {
    Population value;
    std::memcpy(&value, data.data() + offset, sizeof(value));
    if (!std::isfinite(value))
      throw std::runtime_error("Nonfinite raw AA checkpoint slot");
  }
}
case_io::StateStorage Storage() {
  return sizeof(Population) == sizeof(float)
             ? case_io::StateStorage::Hdf5Float
             : case_io::StateStorage::Hdf5Double;
}
std::function<void()> Restore(StateDriver driver, std::uint64_t identity,
                              DistributionFab& state, std::string const& path,
                              amrex::Geometry const& geom, int step) {
  BL_PROFILE("LBM.CheckpointRead");
  double start = amrex::second();
  std::vector<BoundaryLinks> pending;
  case_io::ReadStateArchive(
      Storage(), driver, identity, path, state, Sizes(state, geom, step),
      [&](int id, std::string const& data) {
        auto box = state.boxArray()[id];
        BoundaryLinks links(id, box, geom, step);
        auto count = box.numPts() * d3q19::ndir;
        CheckRaw(data);
        amrex::Gpu::DeviceVector<Population> packed(count);
        amrex::Gpu::htod_memcpy(packed.data(), data.data(),
                                count * sizeof(Population));
        state[id].copyFromMem<amrex::RunOn::Device>(box, 0, d3q19::ndir,
                                                    packed.data());
        amrex::Gpu::streamSynchronize();
        if (links.count) {
          links.data = data.substr(count * sizeof(Population));
          pending.push_back(std::move(links));
        }
      });
  amrex::Print() << "LBM_RESTART_LEVEL path=" << path
                 << " seconds=" << amrex::second() - start << '\n';
  return [&state, pending = std::move(pending)]() {
    for (auto const& links : pending)
      links.Apply(state);
  };
}
std::string Header(std::string const& metadata, int step, int levels,
                   StateDriver driver,
                   std::vector<std::uint64_t> const& identities) {
  std::ostringstream text;

  text << "LBM3D_RESTART_HDF5_2 " << step << " " << levels << " "
       << CheckpointDriverName(driver) << "\n";
  for (auto digest : identities)
    text << digest << "\n";

  for (int i = 0; i < levels; ++i)
    text << i << " " << (std::int64_t(step) << i) << "\n";
  text << metadata;
  return text.str();
}
std::string Marker(std::string const& header) {
  return header.substr(0, header.find(' ') + 1) +
         std::to_string(case_io::Digest(header.data(), header.size(), 0)) +
         "\n";
}

// Probe at most two names on the I/O rank. Save still claims each directory
// exclusively, including later intervals and unplanned wall-clock stops.
void CheckPlannedOutputs(std::string const& prefix, int interval, int start,
                         LoadedCasePackage const& package,
                         SolverParameters const& parameters,
                         DiagnosticsConfig const& diagnostics) {
  if (prefix.empty() || !mpi::IOProcessor())
    return;
  auto check = [&](int step) {
    auto const path = prefix + "_" + std::to_string(step);
    if (fs::exists(fs::symlink_status(path)))
      throw std::runtime_error("Cannot create checkpoint (existing directories "
                               "are protected): " +
                               path + ". Choose a new checkpoint.prefix.");
  };

  auto const plan = parameters.PlanStop(
      LevelCount(package), LevelGeometry(package, 0).CellSize(0), start);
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
        (parameters.wall_time_limit_s > 0 &&
         SolverParameters::WallTimeCheckDue(start, step)))
      throw std::runtime_error("checkpoint.prefix conflicts with " +
                               output.key + " " + output.path + " at step " +
                               std::to_string(step) +
                               ". Choose distinct output paths.");
  }
  int first = -1;
  if (interval > 0) {
    int const offset = interval - start % interval;
    if (offset <= end - start) {
      first = start + offset;
      check(first);
    }
  }
  if (known_end && first != end &&
      (parameters.wall_time_limit_s == 0.0 || end == start))
    check(end);
}
} // namespace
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
  for (int level = 0; level < std::numeric_limits<int>::digits; ++level) {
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
      m_interval(config.interval) {
  auto const& parameters = input_options.parameters;
  auto const& driver = config.driver;
  if (!m_prefix.empty()) {
    if (mpi::IOProcessor()) {
      auto const raw = fs::absolute(m_prefix).parent_path();
      auto const parent = fs::weakly_canonical(raw);
      input::ProtectedInputs(directory, m_restart)
          .Check(parent, "Choose checkpoint.prefix in an existing directory");
      if (!fs::is_directory(raw))
        throw std::runtime_error("Choose checkpoint.prefix in an existing "
                                 "directory outside the package: " +
                                 m_prefix);
    }
    m_writer = driver == "auto" ? case_io::AutoCheckpointDriver()
                                : ParseCheckpointDriver(driver);
    case_io::ValidateDriver(m_writer);
    amrex::Print() << "LBM_CHECKPOINT_DRIVER requested=" << driver
                   << " driver=" << CheckpointDriverName(m_writer) << '\n';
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
  m_metadata = out.str();
  if (m_restart.empty()) {
    CheckPlannedOutputs(m_prefix, m_interval, 0, package, parameters,
                        diagnostics);
    return;
  }
  auto marker = Text(m_restart + "/Complete");
  auto header = Text(m_restart + "/Header");

  std::istringstream input(header);
  std::string magic;
  input >> magic >> m_step;
  if (magic == "LBM3D_RESTART_2")
    throw std::runtime_error(
        "MPI-IO checkpoint retired. Use the pre-HF24 solver with the original "
        "case package to resave as HDF5.");
  if (magic != "LBM3D_RESTART_HDF5_2")
    throw std::runtime_error("HDF5 V2 checkpoint required. For HDF5 V1, use "
                             "the original solver to resume or resave as V2.");
  int stored_levels = 0;
  std::string stored_driver;
  input >> stored_levels >> stored_driver;
  if (!input || stored_levels != levels)
    throw std::runtime_error("Invalid HDF5 level count");
  m_reader = ParseCheckpointDriver(stored_driver);
  case_io::ValidateDriver(m_reader);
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

  auto expected = Header(m_metadata, m_step, levels, m_reader, m_identities);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      input && m_step >= 0 &&
          m_step <= (std::numeric_limits<int>::max() >> (levels - 1)) &&
          marker == Marker(header) &&
          header.compare(0, expected.size(), expected) == 0,
      "Incompatible or incomplete checkpoint: verify precision, nu, "
      "turbulence, grid, "
      "boundary, package and level clocks.");
  ReadExtensions(header.substr(expected.size()));
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!parameters.max_step ||
                                       m_step <= *parameters.max_step,
                                   "max_step precedes restart step.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !parameters.stop_time || m_step * LevelGeometry(package, 0).CellSize(0) <=
                                   *parameters.stop_time,
      "stop_time precedes restart time.");
  for (int level = 0; level < levels; ++level) {
    auto const archive = LevelPath(m_restart, level);
    // A level moved to a different filesystem may be linked back into the
    // restart. Its physical directory is then outside the canonical root.
    // Check only the declared levels, never enumerate HDF5 subfiles.
    if (mpi::IOProcessor() &&
        (!diagnostics.outputs.empty() || !m_prefix.empty()) &&
        fs::is_symlink(archive)) {
      input::ProtectedInputs const relocated({}, archive);
      for (auto const& output : diagnostics.outputs)
        relocated.Check(output.resolved, output.key + ": choose an output");
      if (!m_prefix.empty())
        relocated.Check(
            fs::weakly_canonical(fs::absolute(m_prefix).parent_path()),
            "Choose checkpoint.prefix");
    }
    auto const& boxes = LevelBoxes(package, level);
    case_io::CheckStateArchive(Storage(), m_reader, archive, boxes.size(),
                               std::uint64_t(boxes.numPts()) * d3q19::ndir);
  }
  CheckPlannedOutputs(m_prefix, m_interval, m_step, package, parameters,
                      diagnostics);
  amrex::Print() << "LBM_RESTART path=" << m_restart << " step=" << m_step
                 << " driver=" << CheckpointDriverName(m_reader) << '\n';
}
std::string CheckpointPlan::Summary() const {
  std::ostringstream out;
  if (Restarting())
    out << " restart=" << m_restart << " restart_step=" << m_step
        << " read_driver=" << CheckpointDriverName(m_reader);
  if (!m_prefix.empty())
    out << " checkpoint=" << m_prefix
        << " write_driver=" << CheckpointDriverName(m_writer);
  return out.str();
}

void CheckpointPlan::Configure(CaseDefinition& definition, int level) const {
  if (m_restart.empty())
    return;
  definition.initial_condition =
      [driver = m_reader,
       identity = m_identities.empty() ? 0 : m_identities.at(level),
       step = m_step << level,
       path = LevelPath(m_restart, level)](InitialStateWriter& writer) {
        writer.RestoreRaw(step, [&](DistributionFab& state) {
          return Restore(driver, identity, state, path, writer.Geom(), step);
        });
      };
}
bool CheckpointWriter::Save(std::vector<LBM3D const*> const& levels,
                            RunDiagnostics& diagnostics, bool final) {
  if (m_plan.m_prefix.empty())
    return false;
  int step = levels.front()->Step();
  if (step == m_last ||
      (!final && (!m_plan.m_interval || step % m_plan.m_interval)))
    return false;
  BL_PROFILE("LBM.CheckpointWrite");
  double start = amrex::second();
  for (auto const* level : levels)
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        CheckPhysicalState(*level).Valid(),
        "Refusing to checkpoint invalid AA populations.");
  auto path = m_plan.m_prefix + "_" + std::to_string(step);
  int failed = 0;
  if (mpi::IOProcessor()) {
    std::error_code error;
    failed = !fs::create_directory(path, error);
  }
  mpi::ReduceIntMax(failed);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !failed,
      "Cannot create checkpoint (existing directories are protected): " + path);
  // Commit the diagnostic prefix before publishing the restart marker.
  // No extra communication when no groups are enabled.
  auto const probes = diagnostics.PrepareCheckpoint();
  std::uint64_t bytes = 0;
  amrex::Long extra_bytes = 0;
  std::vector<std::uint64_t> identities(levels.size());
  for (int i = 0; i < levels.size(); ++i) {
    AMREX_ALWAYS_ASSERT(levels[i]->Step() == (std::int64_t(step) << i));
    auto const& state = levels[i]->DistributionState();
    bytes += state.boxArray().numPts() * d3q19::ndir * sizeof(Population);
    identities[i] = case_io::WriteStateArchive(
        Storage(), m_plan.m_writer, LevelPath(path, i), state,
        Sizes(state, levels[i]->DomainGeometry(), levels[i]->Step()),
        [&](int id) {
          auto box = state.boxArray()[id];
          BoundaryLinks links(id, box, levels[i]->DomainGeometry(),
                              levels[i]->Step());
          auto count = box.numPts() * d3q19::ndir;
          amrex::Gpu::DeviceVector<Population> packed(count + links.count);
          state[id].copyToMem<amrex::RunOn::Device>(box, 0, d3q19::ndir,
                                                    packed.data());
          for (auto const& segment : links.segments)
            state[id].copyToMem<amrex::RunOn::Device>(
                segment.box, segment.component, 1,
                packed.data() + count + segment.offset);
          extra_bytes += links.count * sizeof(Population);
          std::string data(packed.size() * sizeof(Population), '\0');
          amrex::Gpu::dtoh_memcpy(data.data(), packed.data(), data.size());
          CheckRaw(data);
          return data;
        });
  }
  mpi::ReduceLongSum(extra_bytes);
  bytes += extra_bytes;
  if (mpi::IOProcessor()) {
    auto header = Header(m_plan.m_metadata, step, levels.size(),
                         m_plan.m_writer, identities) +
                  m_plan.EncodeExtensions();
    auto publish = [&](std::string const& name, std::string const& value) {
      // A late competing file must never be replaced, especially Complete.
      auto target = path + "/" + name;
      StagedTextFile staged;
      if (!staged.Create(target + ".tmp"))
        return false;
      staged.Stream() << value;
      return staged.Finish(target);
    };
    failed = (!probes.empty() && !publish("ProbeSegments", probes)) ||
             !publish("Header", header) || !publish("Complete", Marker(header));
  }
  mpi::ReduceIntMax(failed);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!failed,
                                   "Failed to publish checkpoint " + path);
  m_last = step;
  amrex::Print() << "LBM_CHECKPOINT path=" << path << " step=" << step
                 << " format=hdf5 driver="
                 << CheckpointDriverName(m_plan.m_writer) << " bytes=" << bytes
                 << " seconds=" << amrex::second() - start << '\n';
  return true;
}
} // namespace lbm3d
