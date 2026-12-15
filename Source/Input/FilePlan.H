#ifndef LBM3D_FILE_PLAN_H_
#define LBM3D_FILE_PLAN_H_

#include <filesystem>
#include <string>
#include <vector>

namespace lbm3d::input {

// A declaration is just a name. Resolve only on the I/O rank, before opening
// any output. Writers still claim their destinations at publication time.
struct OutputFile {
  std::string key;
  std::string path;
  std::filesystem::path resolved;
};

// Resolve input trees once on the I/O rank. Callers pass canonical targets
// (or their canonical parent for a generated name such as a checkpoint).
class ProtectedInputs {
public:
  ProtectedInputs(std::string const& package = {},
                  std::string const& restart = {});
  bool HasPackage() const { return !m_package.empty(); }
  void Check(std::filesystem::path const& target,
             std::string const& description) const;

private:
  std::filesystem::path m_package, m_restart;
};

class FilePlan {
public:
  void Input(std::string const& path);
  void Output(std::string const& key, std::string const& path,
              std::string const& label, bool exclusive = false);

  // A user run protects every target and the whole package. Internal callers
  // explicitly mark the formats that also require a new file.
  std::vector<OutputFile> Resolve(ProtectedInputs const& inputs = {}) const;

private:
  struct Request {
    std::string key, path, label;
    bool exclusive;
  };
  std::vector<std::string> m_inputs;
  std::vector<Request> m_outputs;
};

} // namespace lbm3d::input
#endif
