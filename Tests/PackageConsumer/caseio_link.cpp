#include <CasePackage.H>
#include <EbPackage.H>
#include <SurfelPackage.H>

int main() {
  lbm3d::LoadedCasePackage package;
  volatile auto fluid = &lbm3d::ReadRefinedFluidBoxes;
  volatile auto facets = &lbm3d::ReadRefinedSurfelFacetBoxes;
  return lbm3d::LevelCount(package) == 1 && fluid && facets ? 0 : 1;
}
