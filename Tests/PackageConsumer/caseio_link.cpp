#include <CasePackage.H>
#include <EbPackage.H>
#include <SurfelPackage.H>

int main() {
  lbm3d::LoadedCasePackage package;
  return lbm3d::LevelCount(package) == 1 ? 0 : 1;
}
