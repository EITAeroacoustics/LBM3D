#include "FilePlan.H"

#include <map>
#include <stdexcept>
#include <utility>

namespace lbm3d::input {
namespace fs = std::filesystem;

ProtectedInputs::ProtectedInputs(std::string const& package,
                                 std::string const& restart) {
  if (!package.empty())
    m_package = fs::weakly_canonical(fs::absolute(package));
  if (!restart.empty())
    m_restart = fs::weakly_canonical(fs::absolute(restart));
}

void ProtectedInputs::Check(fs::path const& target,
                            std::string const& description) const {
  auto inside = [&](fs::path const& directory) {
    if (directory.empty())
      return false;
    auto const relative = target.lexically_relative(directory);
    return !relative.empty() && *relative.begin() != "..";
  };
  if (inside(m_restart))
    throw std::runtime_error(
        description + " outside the restart directory: " + target.string());
  if (inside(m_package))
    throw std::runtime_error(description +
                             " outside the package: " + target.string());
}

void FilePlan::Input(std::string const& path) {
  if (!path.empty())
    m_inputs.push_back(path);
}

void FilePlan::Output(std::string const& key, std::string const& path,
                      std::string const& label, bool exclusive) {
  if (!path.empty())
    m_outputs.push_back({key, path, label, exclusive});
}

std::vector<OutputFile> FilePlan::Resolve(ProtectedInputs const& roots) const {
  std::vector<OutputFile> outputs;
  if (m_outputs.empty())
    return outputs;
  std::map<fs::path, std::string> inputs;
  for (auto const& path : m_inputs)
    inputs.emplace(fs::weakly_canonical(fs::absolute(path)), path);

  std::map<fs::path, std::size_t> claimed;
  outputs.reserve(m_outputs.size());
  for (auto const& request : m_outputs) {
    auto const& path = request.path;
    auto const raw = fs::absolute(path);
    auto const file = fs::weakly_canonical(raw);
    auto const description = request.key + ": choose a new " + request.label +
                             " in an existing directory";
    roots.Check(file, description);
    if (roots.HasPackage() || request.exclusive) {
      // A missing component before ".." makes open fail even when lexical
      // normalization leaves a directory that exists.
      if (raw.filename().empty() || !fs::is_directory(raw.parent_path()) ||
          fs::exists(fs::symlink_status(raw)))
        throw std::runtime_error(description + ": " + path);
    }
    if (auto input = inputs.find(file); input != inputs.end())
      throw std::runtime_error("Diagnostic output " + path +
                               " overlaps input " + input->second + " (" +
                               request.key + ")");
    auto const [previous, inserted] = claimed.emplace(file, outputs.size());
    if (!inserted) {
      auto const& first = outputs[previous->second];
      throw std::runtime_error("Diagnostic outputs overlap: " + first.path +
                               " and " + path + " (" + first.key + ", " +
                               request.key + ")");
    }
    outputs.push_back({request.key, path, file});
  }
  return outputs;
}
} // namespace lbm3d::input
