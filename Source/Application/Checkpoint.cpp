#include "Checkpoint.H"
#include "RunDiagnostics.H"
#include "SolverInput.H"
#include <BlockArchive.H>
#include <CasePackage.H>
#include <FixedHierarchyDriver.H>
#include <CaseDefinition.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <PhysicalStateDiagnostics.H>
#include <SolverParameters.H>
#include <AMReX_ParmParse.H>
#include <AMReX_BoxList.H>
#include <AMReX_Print.H>
#include <AMReX_BLProfiler.H>
#include <filesystem>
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
char const* DriverName(StateDriver driver) {
  // V1 has an external index and always uses the MPIO file driver.
  return driver == StateDriver::Subfiling ? "subfiling" : "mpio";
}
StateDriver Driver(std::string const& name) {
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
    if (step % 2 == 0 || geom.isAllPeriodic())
      return;
    auto inner = geom.Domain();
    for (int d = 0; d < 3; ++d)
      if (!geom.isPeriodic(d))
        inner.grow(d, -1);
    amrex::BoxList faces;
    if (inner.ok())
      faces = amrex::boxDiff(box, inner);
    else
      faces.push_back(box);
    for (int q = 0; q < d3q19::ndir; ++q) {
      int slot = d3q19::opposite[q];
      amrex::IntVect delta(d3q19::cx[slot], d3q19::cy[slot], d3q19::cz[slot]);
      for (auto const& face : faces) {
        auto outside = amrex::boxDiff(amrex::shift(face, delta), box);
        for (auto const& region : outside) {
          segments.push_back({region, slot, count});
          count += region.numPts();
        }
      }
    }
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
  if (driver != StateDriver::Hdf5V1) {
    text << "LBM3D_RESTART_HDF5_2 " << step << " " << levels << " "
         << DriverName(driver) << "\n";
    for (auto digest : identities)
      text << digest << "\n";
  } else
    text << "LBM3D_RESTART_HDF5_1 " << step << " " << levels << "\n";
  for (int i = 0; i < levels; ++i)
    text << i << " " << (std::int64_t(step) << i) << "\n";
  text << metadata;
  return text.str();
}
std::uint64_t IndexIdentity(std::string const& directory, int levels) {
  std::vector<std::string> names;
  for (int i = 0; i < levels; ++i)
    names.push_back(LevelPath("", i).substr(1) + "/Index");
  return FileIdentity(directory, std::move(names));
}
std::string Marker(std::string const& header, std::uint64_t index_digest) {
  return header.substr(0, header.find(' ') + 1) +
         std::to_string(
             case_io::Digest(header.data(), header.size(), index_digest)) +
         "\n";
}

// Probe at most two names on the I/O rank. Save still claims each directory
// exclusively, including later intervals and unplanned wall-clock stops.
void CheckPlannedOutputs(std::string const& prefix, int interval, int start,
                         LoadedCasePackage const& package,
                         SolverParameters const& parameters) {
  if (prefix.empty() || !mpi::IOProcessor())
    return;
  auto check = [&](int step) {
    auto const path = prefix + "_" + std::to_string(step);
    if (fs::exists(fs::symlink_status(path)))
      throw std::runtime_error("Cannot create checkpoint (existing directories "
                               "are protected): " +
                               path + ". Choose a new checkpoint.prefix.");
  };

  int const limit =
      FixedHierarchyDriver::CheckedStepLimit(LevelCount(package), parameters);
  int end = parameters.max_step.value_or(limit);
  bool known_end = parameters.max_step.has_value();
  if (parameters.stop_time) {
    auto const dt = LevelGeometry(package, 0).CellSize(0);
    if (end * dt >= *parameters.stop_time) {
      // Match the driver's step * dt comparison even at roundoff boundaries.
      int lo = start;
      while (lo < end) {
        int const mid = lo + (end - lo) / 2;
        if (mid * dt < *parameters.stop_time)
          lo = mid + 1;
        else
          end = mid;
      }
      known_end = true;
    }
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
Checkpoint::Checkpoint(std::string const& directory,
                       LoadedCasePackage const& package,
                       SolverParameters const& parameters, bool timing) {
  amrex::ParmParse("restart").query("path", m_restart);
  amrex::ParmParse pp("checkpoint");
  pp.query("prefix", m_prefix);
  if (pp.contains("format"))
    throw std::runtime_error(
        "Remove checkpoint.format. Checkpoints always use HDF5.");
  std::string driver = "auto";
  if (pp.query("hdf5_driver", driver) && m_prefix.empty())
    throw std::runtime_error(
        "checkpoint.hdf5_driver requires checkpoint.prefix");
  if (!m_prefix.empty()) {
    if (mpi::IOProcessor()) {
      auto const parent =
          fs::weakly_canonical(fs::absolute(m_prefix).parent_path());
      auto const relative = parent.lexically_relative(
          fs::weakly_canonical(fs::absolute(directory)));
      if (!fs::is_directory(parent) ||
          (!relative.empty() && *relative.begin() != ".."))
        throw std::runtime_error("Choose checkpoint.prefix in an existing "
                                 "directory outside the package: " +
                                 m_prefix);
    }
    m_writer =
        driver == "auto" ? case_io::AutoCheckpointDriver() : Driver(driver);
    case_io::ValidateDriver(m_writer);
    amrex::Print() << "LBM_CHECKPOINT_DRIVER requested=" << driver
                   << " driver=" << DriverName(m_writer) << '\n';
  }
  bool interval = pp.query("interval", m_interval);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !interval || (m_interval > 0 && !m_prefix.empty()),
      "checkpoint.interval requires a prefix and a positive value.");
  if (m_restart.empty() && m_prefix.empty())
    return;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !timing, "Disable pure-step timing for checkpoint or restart.");
  int levels = LevelCount(package);
  std::ostringstream out;
  out << std::setprecision(17) << "D3Q19 BGK EQ3 AA dimensionless "
      << population_representation << " " << sizeof(Population)
      << " rho0=1 weights=v1 nu=" << parameters.nu;
  if (parameters.smagorinsky_cs) {
    out << " smagorinsky=v1 cs=" << *parameters.smagorinsky_cs << " wall=";
    if (parameters.spalding_layer)
      out << "spalding=v1 kappa=0.4 B=5.5 sample=old_center layer="
          << parameters.spalding_layer;
    else if (EbSpaldingEnabled())
      out << "eb_spalding=v2 kappa=0.4 B=5.5 sample=eb2_old "
             "pressure=sample_rho";
    else
      out << "resolved";
  }
  out << " static=" << StaticIdentity(directory, package) << "\n";
  for (int i = 0; i < levels; ++i)
    out << "dt " << i << " " << LevelGeometry(package, i).CellSize(0) << "\n";
  out << Text(directory + "/Header");
  m_metadata = out.str();
  if (m_restart.empty()) {
    CheckPlannedOutputs(m_prefix, m_interval, 0, package, parameters);
    return;
  }
  auto marker = Text(m_restart + "/Complete");
  auto header = Text(m_restart + "/Header");

  std::istringstream input(header);
  std::string magic;
  input >> magic >> m_step;
  bool indexed = magic == "LBM3D_RESTART_HDF5_2";
  if (magic == "LBM3D_RESTART_2")
    throw std::runtime_error(
        "MPI-IO checkpoint retired. Use the pre-HF24 solver with the original "
        "case package to resave as HDF5.");
  if (!indexed && magic != "LBM3D_RESTART_HDF5_1")
    throw std::runtime_error(
        "Incompatible or incomplete checkpoint: unknown HDF5 version.");
  if (indexed) {
    int stored_levels = 0;
    input >> stored_levels >> driver;
    if (!input || stored_levels != levels)
      throw std::runtime_error("Invalid HDF5 level count");
    m_reader = Driver(driver);
    case_io::ValidateDriver(m_reader);
    m_identities.resize(levels);
    for (auto& digest : m_identities)
      input >> digest;
  }
  auto index_digest = indexed ? 0 : IndexIdentity(m_restart, levels);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      input && m_step >= 0 &&
          m_step <= (std::numeric_limits<int>::max() >> (levels - 1)) &&
          marker == Marker(header, index_digest) &&
          header == Header(m_metadata, m_step, levels, m_reader, m_identities),
      "Incompatible or incomplete checkpoint: verify precision, nu, "
      "turbulence, grid, "
      "boundary, package and level clocks.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!parameters.max_step ||
                                       m_step <= *parameters.max_step,
                                   "max_step precedes restart step.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !parameters.stop_time || m_step * LevelGeometry(package, 0).CellSize(0) <=
                                   *parameters.stop_time,
      "stop_time precedes restart time.");
  CheckPlannedOutputs(m_prefix, m_interval, m_step, package, parameters);
  amrex::Print() << "LBM_RESTART path=" << m_restart << " step=" << m_step
                 << " driver=" << DriverName(m_reader) << '\n';
}
void Checkpoint::Configure(CaseDefinition& definition, int level) const {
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
void Checkpoint::Save(std::vector<LBM3D const*> const& levels,
                      RunDiagnostics& diagnostics, bool final) {
  if (m_prefix.empty())
    return;
  int step = levels.front()->Step();
  if (step == m_last || (!final && (!m_interval || step % m_interval)))
    return;
  BL_PROFILE("LBM.CheckpointWrite");
  double start = amrex::second();
  for (auto const* level : levels)
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        CheckPhysicalState(*level).Valid(),
        "Refusing to checkpoint invalid AA populations.");
  auto path = m_prefix + "_" + std::to_string(step);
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
  auto const probes = diagnostics.FlushProbesForCheckpoint();
  std::uint64_t bytes = 0;
  amrex::Long extra_bytes = 0;
  std::vector<std::uint64_t> identities(levels.size());
  for (int i = 0; i < levels.size(); ++i) {
    AMREX_ALWAYS_ASSERT(levels[i]->Step() == (std::int64_t(step) << i));
    auto const& state = levels[i]->DistributionState();
    bytes += state.boxArray().numPts() * d3q19::ndir * sizeof(Population);
    identities[i] = case_io::WriteStateArchive(
        Storage(), m_writer, LevelPath(path, i), state,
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
    auto header = Header(m_metadata, step, levels.size(), m_writer, identities);
    auto publish = [&](std::string const& name, std::string const& value) {
      std::ofstream out(path + "/" + name + ".tmp");
      out << value;
      out.close();
      std::error_code error;
      if (out)
        fs::rename(path + "/" + name + ".tmp", path + "/" + name, error);
      return out.good() && !error;
    };
    failed = (!probes.empty() && !publish("ProbeSegments", probes)) ||
             !publish("Header", header) ||
             !publish("Complete", Marker(header, 0));
  }
  mpi::ReduceIntMax(failed);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!failed,
                                   "Failed to publish checkpoint " + path);
  m_last = step;
  amrex::Print() << "LBM_CHECKPOINT path=" << path << " step=" << step
                 << " format=hdf5 driver=" << DriverName(m_writer)
                 << " bytes=" << bytes << " seconds=" << amrex::second() - start
                 << '\n';
}
} // namespace lbm3d
