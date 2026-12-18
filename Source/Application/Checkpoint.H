#ifndef LBM3D_CHECKPOINT_H_
#define LBM3D_CHECKPOINT_H_
#include <BlockArchive.H>
#include <filesystem>
#include <string>
#include <map>
#include <vector>
namespace lbm3d {
struct CaseDefinition;
struct LoadedCasePackage;
struct SolverInput;
class LBM3D;
struct DiagnosticsConfig;
class RunDiagnostics;
struct CheckpointConfig {
  std::string prefix, restart, driver = "auto";
  int interval = 0;
};
class CheckpointPlan {
public:
  static void CheckWorkingDirectory(std::string const& restart,
                                    std::filesystem::path const& cwd);
  CheckpointPlan(std::string const& directory, LoadedCasePackage const& package,
                 SolverInput const& input, CheckpointConfig const& config,
                 DiagnosticsConfig const& diagnostics);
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

private:
  friend class CheckpointWriter;
  std::string m_prefix, m_restart, m_metadata;
  struct Extension {
    unsigned version;
    std::string payload;
    bool claimed = false;
  };
  std::map<std::string, Extension> m_extensions;
  void ReadExtensions(std::string const& suffix);
  std::string EncodeExtensions() const;
  case_io::StateDriver m_reader = case_io::StateDriver::Mpio;
  case_io::StateDriver m_writer = case_io::StateDriver::Mpio;
  std::vector<std::uint64_t> m_identities;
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
  bool Save(std::vector<LBM3D const*> const& levels,
            RunDiagnostics& diagnostics, bool final);

private:
  CheckpointPlan const& m_plan;
  int m_last = -1;
};
} // namespace lbm3d
#endif
