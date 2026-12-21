#ifndef LBM3D_INPUT_SESSION_H_
#define LBM3D_INPUT_SESSION_H_

#include "UserInput.H"
#include <cstdio>
#include <filesystem>
#include <memory>

namespace lbm3d::input {

struct RunResult {
  int step;
  double time;
  std::string reason;
};

class InputSession {
public:
  // The application knows which restart subdirectories may be relocated.
  // Check on the I/O rank before creating the effective input record.
  using CheckRestartLocation = void (*)(std::string const& restart,
                                        std::filesystem::path const& cwd);
  InputSession(int& argc, char**& argv, Stage stage,
               ReadOptions extra = nullptr,
               CheckRestartLocation check_restart_location = nullptr);
  std::vector<OutputFile> const& Outputs() const { return m_outputs; }
  bool CheckOnly() const { return m_check; }
  bool Enabled() const { return m_enabled; }
  void Report(std::string const& message) const;
  void Finish(RunResult const& result) const;
  void FinishPackage(std::string const& directory) const;

private:
  void WriteRecord(std::string const& message, bool final) const;
  void Configure(int argc, char** argv, Stage stage, ReadOptions extra,
                 CheckRestartLocation check_restart_location);
  std::vector<OutputFile> m_outputs;
  bool m_check = false;
  bool m_enabled = false;
  // Reporting changes the record, not the validated input configuration.
  mutable std::unique_ptr<std::FILE, decltype(&std::fclose)> m_record{
      nullptr, &std::fclose};
};

} // namespace lbm3d::input
#endif
