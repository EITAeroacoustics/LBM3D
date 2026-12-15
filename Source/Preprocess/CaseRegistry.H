#ifndef LBM3D_CASE_REGISTRY_H_
#define LBM3D_CASE_REGISTRY_H_

#include <UserInput.H>
#include <array>
#include <string>
#include <variant>

namespace lbm3d {
struct PreprocessCase;

namespace preprocess {
// Analytic initializers prescribe an axis pair on each axis. Cases with
// initial velocity use the common open-boundary and sponge checks instead.
// velocity borrows the parsed entry only until ReadPreprocessOptions returns.
using RequiredFaces = std::array<std::string, 3>;
struct VelocityInput {
  input::Entry const& velocity;
  bool per_face = false;
  std::string velocity_prefix;
  std::string reference_density;
  void (&write_boundary)(input::OptionReader&, std::string const& axis,
                         std::string const& value);
  void (*read_force)(input::OptionReader&, bool open) = nullptr;
};

using InitialOptions = std::variant<RequiredFaces, VelocityInput>;

struct CaseRegistration {
  char const* type;
  PreprocessCase (*make)();
  InitialOptions (*read)(input::OptionReader&, input::Entry const& type,
                         bool refined);
  bool surface = false;
  char const* alias_of = nullptr;

  char const* Kind() const { return alias_of ? alias_of : type; }
};

CaseRegistration const& FindCase(input::Entry const& type);
CaseRegistration const& FindNativeCase(std::string const& kind);
void ReadPreprocessOptions(input::OptionReader& options);

} // namespace preprocess
} // namespace lbm3d
#endif
