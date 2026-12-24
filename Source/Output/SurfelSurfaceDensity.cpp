#include "SurfelSurfaceDensity.H"
#include "ScientificOutput.H"
#include <CasePackage.H>
#include <SurfelPackagePrivate.H>
#include <SurfaceSupportArchive.H>
#include <LBM3D.H>
#include <AMReX_BLProfiler.H>

namespace lbm3d {
void WriteSurfelSurfaceDensity(
    LBM3D const& finest, LoadedCasePackage const& package,
    std::string const& package_directory, OutputMask const& mask,
    std::unique_ptr<SurfaceOutputPlan>& plan, std::string const& output_path,
    int first_step, CentroidBudget* budget,
    std::optional<std::vector<SurfelBoxData>> initial_facets) {
  BL_PROFILE("LBM.WriteSurfelSurfaceDensity");
  auto const& state = finest.DistributionState();
  if (!plan) {
    case_io::RecordLayout const layout(state);
    auto facets = initial_facets ? std::move(*initial_facets)
                                 : case_io::ReadRefinedSurfelFacetBoxes(
                                       package_directory, package, layout);
    auto tables = case_io::ReadSurfaceSupport(
        package_directory, package.surfel_level, finest.DomainGeometry(),
        state.boxArray(), layout, facets);
    plan = std::make_unique<SurfaceOutputPlan>();
    plan->sampling = MakeSurfaceSamplingPlan(
        finest.DomainGeometry(), state.boxArray(), state.DistributionMap(),
        mask, package.surfel_level, std::move(facets), "native surface",
        nullptr, SupportSearch::Standard, std::move(tables));
    if (budget)
      budget->Cache(plan->sampling);
  }
  auto samples = SampleSurfaceDensity(finest, mask, package.surfel_level,
                                      plan->sampling, plan->frame);
  SurfaceMeshView mesh{state.boxArray(), state.DistributionMap(), finest.Time(),
                       finest.Step() >> package.surfel_level};
  WriteSurfaceXdmf(output_path, mesh, plan->sampling.facets, samples,
                   plan->layout, first_step);
  // Appended frames reference the first frame's geometry. Keep the
  // facet order and diagnostic IDs, releasing only our native vertices.
  if (mesh.coarse_step == first_step)
    plan->sampling.ReleaseVertices();
}
} // namespace lbm3d
