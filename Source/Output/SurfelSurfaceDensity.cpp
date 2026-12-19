#include "SurfelSurfaceDensity.H"
#include "ScientificOutput.H"
#include <CasePackage.H>
#include <SurfelPackage.H>
#include <LBM3D.H>
#include <AMReX_BLProfiler.H>

namespace lbm3d {
void WriteSurfelSurfaceDensity(LBM3D const& finest,
                               LoadedCasePackage const& package,
                               std::string const& package_directory,
                               OutputMask const& mask,
                               std::unique_ptr<SurfaceOutputPlan>& plan,
                               std::string const& output_path, int first_step) {
  BL_PROFILE("LBM.WriteSurfelSurfaceDensity");
  if (!plan) {
    auto facets = ReadRefinedSurfelFacetBoxes(
        package_directory, package,
        finest.DistributionState().DistributionMap());
    plan = std::make_unique<SurfaceOutputPlan>();
    plan->sampling = MakeSurfaceSamplingPlan(
        finest.DomainGeometry(), finest.DistributionState().boxArray(),
        finest.DistributionState().DistributionMap(), mask,
        package.surfel_level, std::move(facets), "native surface");
  }
  auto samples = SampleSurfaceDensity(finest, mask, package.surfel_level,
                                      plan->sampling, plan->frame);
  WriteSurfaceXdmf(output_path, finest, finest.Step() >> package.surfel_level,
                   plan->sampling.facets, samples, plan->layout, first_step);
}
} // namespace lbm3d
