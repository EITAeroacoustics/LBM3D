#ifndef LBM3D_SURFEL_RUN_ADAPTER_H_
#define LBM3D_SURFEL_RUN_ADAPTER_H_

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace amrex {
class Geometry;
}

namespace lbm3d {

namespace input {
class ResourceLog;
}
struct DiagnosticsConfig;
enum class WallModel;
class LBM3D;
class OutputMask;
struct SurfaceSamplingPlan;
class PopulationStepCorrection;
struct GridLayout;
struct SurfaceOptions {
  bool feedback;
  bool check_only;
  bool check_points;
  int load_interval;
  std::string density_path;
#if LBM_ENABLE_TEST_HOOKS
  int limit_window = 0;
#endif
};
struct LoadedCasePackage;
struct SurfelBoxData;

class SurfelRunAdapter;

// Validate package and timing constraints before partitioning. Build the
// rank-local correction only after the plan has selected the real ownership.
SurfaceOptions ReadSurfaceOptions(LoadedCasePackage const& package,
                                  WallModel wall,
                                  DiagnosticsConfig const& diagnostics,
                                  bool user_mode, bool check_only);
std::unique_ptr<SurfelRunAdapter>
PrepareSurface(std::string const& directory, LoadedCasePackage const& package,
               std::vector<GridLayout> const& layouts,
               std::vector<amrex::Geometry> const& geometries, OutputMask* mask,
               SurfaceOptions const& options,
               input::ResourceLog const& resources);

namespace ibm {
class CompositeFluidVolumeCorrection;
class ReflectedTransportCorrection;
} // namespace ibm

// Own the Surfel correction and its application diagnostics for one run.
// The hierarchy driver remains unaware of Surfel output and load sampling.
class SurfelRunAdapter {
public:
  SurfelRunAdapter(std::string directory, LoadedCasePackage const& package,
                   std::vector<GridLayout> const& layouts,
                   std::vector<amrex::Geometry> const& geometries,
                   OutputMask* mask, SurfaceOptions const& options);
  ~SurfelRunAdapter();

  double FluidMass(std::vector<LBM3D const*> const& levels,
                   double composite_mass);
  bool ObservesSteps() const {
#if LBM_ENABLE_TEST_HOOKS
    if (m_window > 0)
      return true;
#endif
    return m_load_interval > 0;
  }
  PopulationStepCorrection* Correction() const;
  void Initialize(std::vector<LBM3D const*> const& levels);
  void AfterStep(std::vector<LBM3D const*> const& levels,
                 std::optional<double> composite_mass);
  void WriteFrame(LBM3D const& finest, int first_step);
  void Finish(std::vector<LBM3D const*> const& levels,
              double final_composite_mass);

private:
#if LBM_ENABLE_TEST_HOOKS
  int m_window = 0, m_first_coarse = 0, m_first_fine = 0;
  void FlushWindow(int coarse, int fine);
#endif
  void PrintFluidMass(char const* label,
                      std::vector<LBM3D const*> const& levels,
                      double composite_mass);

  std::string m_directory;
  LoadedCasePackage const& m_package;
  std::string m_surface_density_path;
  OutputMask const* m_mask;
  std::unique_ptr<SurfaceSamplingPlan> m_surface;
  bool m_surface_series = false;
  int m_load_interval = 0;
  int m_mass_step = -1;
  double m_missing_mass = 0.;
  double m_base_volume = 0.0;
  std::unique_ptr<ibm::ReflectedTransportCorrection> m_reflected;
  std::vector<std::vector<SurfelBoxData>> m_fluid_boxes_by_level;
  std::unique_ptr<ibm::CompositeFluidVolumeCorrection> m_fluid_correction;
};

} // namespace lbm3d

#endif
