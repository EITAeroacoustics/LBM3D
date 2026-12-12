#ifndef LBM3D_USER_INPUT_H_
#define LBM3D_USER_INPUT_H_

#include <map>
#include <string>
#include <vector>

namespace lbm3d::input {

enum class Stage { Preprocess, Solve };
using Values = std::vector<std::string>;
using Settings = std::map<std::string, Values>;

struct Configuration {
  Settings parameters;
  std::string summary;
};

// Parse one stage only. No filesystem, MPI or accelerator state is needed.
Configuration Parse(std::string const& path, std::string const& text,
                    Stage stage);

} // namespace lbm3d::input
#endif
