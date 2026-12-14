#ifndef LBM3D_CHECKPOINT_H_
#define LBM3D_CHECKPOINT_H_
#include <BlockArchive.H>
#include <string>
#include <vector>
namespace lbm3d {
struct CaseDefinition;
struct LoadedCasePackage;
struct SolverParameters;
class LBM3D;
class RunDiagnostics;
class Checkpoint {
public:
  Checkpoint(std::string const& directory, LoadedCasePackage const& package,
             SolverParameters const& parameters, bool timing);
  void Configure(CaseDefinition& definition, int level) const;
  bool Periodic() const { return m_interval > 0; }
  void Save(std::vector<LBM3D const*> const& levels,
            RunDiagnostics& diagnostics, bool final = false);

private:
  std::string m_prefix, m_restart, m_metadata;
  case_io::StateDriver m_reader = case_io::StateDriver::Hdf5V1;
  case_io::StateDriver m_writer = case_io::StateDriver::Mpio;
  std::vector<std::uint64_t> m_identities;
  int m_interval = 0, m_step = 0, m_last = -1;
};
} // namespace lbm3d
#endif
