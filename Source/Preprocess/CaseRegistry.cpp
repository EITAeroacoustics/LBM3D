#include "CaseRegistry.H"
#include "UniformCase.H"

#if LBM_HAS_BENCHMARK_CASES
#include <ChannelCase.H>
#include <ChannelInput.H>
#include <SphereCase.H>
#include <SphereInput.H>
#include <SquareDuctCase.H>
#include <SquareDuctInput.H>
#include <TGVCase.H>
#include <TGVInput.H>
#endif

#include <stdexcept>

namespace lbm3d::preprocess {
namespace {
void ReadUniformForce(input::OptionReader& options, bool open) {
  if (!options.Has("force.density_x"))
    return;
  auto const& force = options.Read("force.density_x", "case.force_x");
  if (force.NumberAt<double>() != 0 && open)
    force.Fail("open boundaries require zero force; remove force.density_x "
               "or set it to 0 with an inlet, outlet or far_field");
}

void WriteUniformBoundary(input::OptionReader& reader, std::string const& axis,
                          std::string const& value) {
  reader.Set("case.boundary_" + axis, {value});
}

InitialOptions ReadUniformOptions(input::OptionReader& options,
                                  input::Entry const&, bool) {
  options.Read("initial.density", "case.rho").Positive();
  return VelocityInput{.velocity = options.Read("initial.velocity", "", 3),
                       .velocity_prefix = "case.u",
                       .reference_density = "case.outlet_rho",
                       .write_boundary = WriteUniformBoundary,
                       .read_force = ReadUniformForce};
}

// The same build-time list drives user input and native AMReX dispatch.
// fixed_stl keeps its public name in the replay file but uses the native
// uniform initializer with a required STL and common boundary state.
constexpr CaseRegistration uniform{"uniform", MakeUniformCase,
                                   ReadUniformOptions};
constexpr CaseRegistration cases[] = {
    uniform,
#if LBM_HAS_BENCHMARK_CASES
    {"channel_wmles", channel::MakePreprocessCase, channel::ReadInitialOptions},
    {"tgv", tgv3d::MakePreprocessCase, tgv3d::ReadInitialOptions},
    {"square_duct", square_duct::MakePreprocessCase,
     square_duct::ReadInitialOptions},
#endif
    {"assembly", uniform.make, uniform.read, true, uniform.type},
    {"fixed_stl", uniform.make, uniform.read, true, uniform.type},
#if LBM_HAS_BENCHMARK_CASES
    {"sphere_static", sphere3d::MakePreprocessCase,
     sphere3d::ReadInitialOptions, true},
#endif
};

std::string SupportedNames(bool native) {
  std::string result;
  for (auto const& item : cases) {
    if (native && item.alias_of)
      continue;
    if (!result.empty())
      result += ", ";
    result += item.type;
  }
#if !LBM_HAS_BENCHMARK_CASES
  result += ". Development cases require LBM_BUILD_BENCHMARK_CASES=ON.";
#endif
  return result;
}
} // namespace

CaseRegistration const& FindCase(input::Entry const& type) {
  for (auto const& item : cases)
    if (type.words.front() == item.type)
      return item;
  type.Fail("expected " + SupportedNames(false));
}

CaseRegistration const& FindNativeCase(std::string const& kind) {
  for (auto const& item : cases)
    if (!item.alias_of && kind == item.type)
      return item;
  throw std::invalid_argument("case.kind supports " + SupportedNames(true));
}
} // namespace lbm3d::preprocess
