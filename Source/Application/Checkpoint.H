#ifndef LBM3D_CHECKPOINT_H_
#define LBM3D_CHECKPOINT_H_
#include <ArchiveDriver.H>
#include <BlockArchive.H>
#include <future>
#include <filesystem>
#include <optional>
#include <string>
#include <map>
#include <vector>
namespace lbm3d {
struct CaseDefinition;
struct LoadedCasePackage;
struct SolverInput;
struct StopPlan;
class LBM3D;
struct DiagnosticsConfig;
class RunDiagnostics;
struct CheckpointConfig {
  std::string prefix, restart, driver;
  int interval = 0;
};
class CheckpointPlan {
public:
  static void CheckWorkingDirectory(std::string const& restart,
                                    std::filesystem::path const& cwd);
  CheckpointPlan(std::string const& directory, LoadedCasePackage const& package,
                 SolverInput const& input, CheckpointConfig const& config,
                 DiagnosticsConfig const& diagnostics);
  void CheckRestartArchives(LoadedCasePackage const& package,
                            DiagnosticsConfig const& diagnostics) const;
  void CheckPlannedOutputs(StopPlan const& plan, bool wall_limit,
                           DiagnosticsConfig const& diagnostics) const;
  int StartStep() const { return m_step; }
  // Required extensions are claimed once during assembly and updated before
  // Save.
  std::string ClaimExtension(std::string const& key, unsigned version,
                             bool enabled, std::string const& option);
  void UpdateExtension(std::string const& key, std::string payload);
  void ValidateExtensions() const;
  bool Restarting() const { return !m_restart.empty(); }
  std::string Summary() const;
  void Configure(CaseDefinition& definition, int level) const;
  bool WritesState() const { return !m_prefix.empty(); }
  bool Periodic() const { return m_interval > 0; }
  std::optional<int> FirstPeriodicStep(int end) const;

private:
  friend class CheckpointWriter;
  std::string m_prefix, m_restart, m_metadata;
  case_io::Driver m_read_driver = case_io::Driver::Mpio;
  case_io::Driver m_write_driver = case_io::Driver::Mpio;
  struct Extension {
    unsigned version;
    std::string payload;
    bool claimed = false;
  };
  std::map<std::string, Extension> m_extensions;
  void ReadExtensions(std::string const& suffix);
  std::string EncodeExtensions() const;
  std::vector<std::uint64_t> m_identities;
  bool m_report_storage = false;
  bool m_has_probes = false;
  bool m_read_native = false, m_write_native = false;
  int m_interval = 0, m_step = 0;
};

// Only the writer tracks publication.
class CheckpointWriter {
public:
  explicit CheckpointWriter(CheckpointPlan const& plan) : m_plan(plan) {}
  bool Due(int step, bool final) const {
    return !m_plan.m_prefix.empty() && step != m_last &&
           (final || (m_plan.m_interval && step % m_plan.m_interval == 0));
  }
  ~CheckpointWriter();
  CheckpointWriter(CheckpointWriter const&) = delete;
  CheckpointWriter& operator=(CheckpointWriter const&) = delete;
  // Collective on the main thread at common coarse-step boundaries.
  void Poll() {
    if (m_pending)
      Progress(false);
  }
  void Drain();
  // Only the caller-owned char buffer survives a periodic write. The
  // archive's staging estimate already contains this allocation.
  std::size_t RetainedBytes() const { return m_archive_buffer.capacity(); }
  bool Save(std::vector<LBM3D const*> const& levels,
            RunDiagnostics& diagnostics, bool final);

private:
  CheckpointPlan const& m_plan;
  // Shared by all levels and periodic writes, never by concurrent writers.
  case_io::HostBuffer<char> m_archive_buffer = case_io::HostStorage<char>();
  // A failure survives polling until all persistence tasks have finished.
  enum Persistence { Succeeded, Failed, Busy };
  struct Publication {
    Persistence local = Busy;
    std::future<bool> persistence;
    std::string path, probes;
    std::vector<std::uint64_t> identities;
    int step;
    std::uint64_t bytes;
    double start;
  };
  int WriteMarker(Publication const& pending) const noexcept;
  void Publish(Publication const& pending);
  void Progress(bool wait);
  std::optional<Publication> m_pending;
  int m_last = -1;
};
} // namespace lbm3d
#endif
