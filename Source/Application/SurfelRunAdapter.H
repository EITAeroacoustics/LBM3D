#ifndef LBM3D_SURFEL_RUN_ADAPTER_H_
#define LBM3D_SURFEL_RUN_ADAPTER_H_

#include <memory>
#include <EbWallParameters.H>
#include <MeshLayout.H>
#include <map>
#include <array>
#include <SurfelData.H>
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
class LBM3D;
class OutputMask;
struct SurfaceOutputPlan;
struct SurfaceSamplingPlan;
class CentroidBudget;
struct GridLayout;
struct SurfaceOptions {
  bool check_only;
  bool check_points;
  int load_interval;
  std::string density_path;
  bool report_storage = false;
  std::optional<EbWallParameters> wall{};
  int wall_interval = 0;
  std::string wall_path{};
};
struct LoadedCasePackage;

class SurfelRunAdapter;

// Validate package and timing constraints before partitioning. Build the
// rank-local correction only after the plan has selected the real ownership.
SurfaceOptions ReadSurfaceOptions(LoadedCasePackage const& package,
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
struct WallObservation;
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
  auto& NativeSampling() { return m_sampling; }

  double FluidMass(std::vector<LBM3D const*> const& levels,
                   double composite_mass);
  bool ObservesSteps() const {
    return m_load_interval > 0 || m_wall_interval > 0;
  }
  std::vector<SurfelBoxData> const* RestCells(int level) const {
    return m_wall ? &m_fluid_boxes_by_level.at(level) : nullptr;
  }
  ibm::ReflectedTransportCorrection* Correction() const;
  void Initialize(std::vector<LBM3D const*> const& levels);
  void AfterStep(std::vector<LBM3D const*> const& levels,
                 std::optional<double> composite_mass);
  void WriteFrame(LBM3D const& finest, int first_step,
                  CentroidBudget* budget = nullptr);
  void Finish(std::vector<LBM3D const*> const& levels,
              double final_composite_mass);

private:
  void PrintFluidMass(char const* label,
                      std::vector<LBM3D const*> const& levels,
                      double composite_mass);

  std::string m_directory;
  LoadedCasePackage const& m_package;
  std::string m_surface_density_path;
  OutputMask const* m_mask;
  std::unique_ptr<SurfaceOutputPlan> m_surface;
  std::shared_ptr<SurfaceSamplingPlan> m_sampling;
  bool m_report_storage;
  int m_load_interval = 0;
  bool m_wall = false;
  int m_wall_interval = 0, m_first_wall = -1;
  std::string m_wall_path;
  struct WallRoute {
    struct Remote {
      int source, slot;
    };
    int jobs = -1;
    std::vector<Remote> remote;
    std::vector<int> to, from;
    void Exchange(std::vector<ibm::WallObservation>& rows, LBM3D const& finest);
  } m_wall_route;
  MeshRows m_wall_rows;
  std::map<std::array<int, 3>, std::array<double, 3>> m_wall_centers;
  void PlanWallSample(std::vector<LBM3D const*> const& levels);
  void WriteWallSample(std::vector<LBM3D const*> const& levels);
  int m_mass_step = -1;
  double m_missing_mass = 0.;
  double m_base_volume = 0.0;
  std::unique_ptr<ibm::ReflectedTransportCorrection> m_reflected;
  std::vector<std::vector<SurfelBoxData>> m_fluid_boxes_by_level;
  std::unique_ptr<ibm::CompositeFluidVolumeCorrection> m_fluid_correction;
};

} // namespace lbm3d

#endif
