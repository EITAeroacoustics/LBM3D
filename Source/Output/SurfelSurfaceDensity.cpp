#include "SurfelSurfaceDensity.H"
#include "ScientificOutput.H"
#include <CasePackage.H>
#include <SurfelPackagePrivate.H>
#include <SurfaceSupportArchive.H>
#include <LBM3D.H>
#include <AMReX_BLProfiler.H>

namespace lbm3d {
void WriteSurfelSurfaceDensity(LBM3D const& finest,
                               LoadedCasePackage const& package,
                               std::string const& package_directory,
                               OutputMask const& mask,
                               std::unique_ptr<SurfaceOutputPlan>& plan,
                               std::string const& output_path, int first_step,
                               CentroidBudget* budget,
                               std::shared_ptr<SurfaceSamplingPlan>& sampling) {
  BL_PROFILE("LBM.WriteSurfelSurfaceDensity");
  auto const& state = finest.DistributionState();
  if (!plan) {
    // A fixed single wall already bound the archive tables and AMReX grid.
    // Other walls can supply only the original, unfiltered facet partition.
    if (!sampling || !sampling->grid) {
      case_io::RecordLayout const layout(state);
      if (!sampling) {
        sampling = std::make_shared<SurfaceSamplingPlan>();
        sampling->facets = case_io::ReadRefinedSurfelFacetBoxes(
            package_directory, package, layout);
      }
      auto tables = case_io::ReadSurfaceSupport(
          package_directory, package.surfel_level, finest.DomainGeometry(),
          state.boxArray(), layout, sampling->facets);
      *sampling = MakeSurfaceSamplingPlan(
          finest.DomainGeometry(), state.boxArray(), state.DistributionMap(),
          mask, package.surfel_level, std::move(sampling->facets),
          "native surface", nullptr, SupportSearch::Standard,
          std::move(tables));
    }
    plan = std::make_unique<SurfaceOutputPlan>();
    if (budget)
      budget->Cache(*sampling);
  }
  auto samples = SampleSurfaceDensity(finest, mask, package.surfel_level,
                                      *sampling, plan->frame);
  SurfaceMeshView mesh{state.boxArray(), state.DistributionMap(), finest.Time(),
                       finest.Step() >> package.surfel_level};
  WriteSurfaceXdmf(output_path, mesh, sampling->facets, samples, plan->layout,
                   first_step);
  // Appended frames reference the first frame's geometry. Keep the
  // facet order and diagnostic IDs, releasing vertices after both meshes exist.
  if (mesh.coarse_step == first_step)
    sampling->ReleaseVertices(state.boxArray());
}
} // namespace lbm3d
