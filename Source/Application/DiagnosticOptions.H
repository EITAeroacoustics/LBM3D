#ifndef LBM3D_DIAGNOSTIC_OPTIONS_H_
#define LBM3D_DIAGNOSTIC_OPTIONS_H_

#include <string>

namespace lbm3d {
namespace input {
class FilePlan;
class OptionReader;
} // namespace input

// User keys and their files are declared together. Direct AMReX inputs use
// the same naming rules when no user session has supplied a validated plan.
void ReadDiagnosticOptions(input::OptionReader& options);
bool ValidProbeName(std::string const& name);
bool ValidProbeField(std::string const& field);
bool ValidPointInterpolation(std::string const& mode);
void DeclareProbe(input::FilePlan& files, std::string const& key,
                  std::string const& points, std::string const& output);
enum class VolumeFormat;
struct VolumeRequest;
VolumeFormat ParseVolumeFormat(std::string const& name);
void DeclareVolume(input::FilePlan& files, std::string const& key,
                   VolumeRequest const& request);
void DeclareField(input::FilePlan& files, std::string const& key,
                  std::string const& path);

} // namespace lbm3d
#endif
