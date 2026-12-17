#include <FwhPackage.H>
#include <FwhStencil.H>
#include <AMReX_Print.H>
#include <cmath>

namespace {
using namespace lbm3d;
void Check(bool ok, std::string const& detail) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ok, "FW-H readback: " + detail);
}
void CheckStencil() {
  amrex::Box domain(amrex::IntVect(0), amrex::IntVect(511, 255, 255));
  amrex::Geometry geometry(
      domain, amrex::RealBox({0., 0., 0.}, {128., 64., 64.}), 0, {0, 0, 0});
  std::array<double, 3> point{28.125, 24.125, 24.125};
  for (int d = 0; d <= 3; ++d) {
    auto stencil = MakeFwhStencil(point, geometry);
    Check(stencil.count == (1 << d), "zero weights must be removed");
    // Tensor-product linear interpolation must reproduce all eight basis
    // functions.
    for (int mask = 0; mask < 8; ++mask) {
      auto basis = [&](auto position) {
        double value = 1.;
        for (int axis = 0; axis < 3; ++axis)
          if (mask & (1 << axis))
            value *= position[axis];
        return value;
      };
      double interpolated = 0.;
      for (int k = 0; k < stencil.count; ++k) {
        auto const& source = stencil.sources[k];
        std::array<double, 3> center;
        for (int axis = 0; axis < 3; ++axis)
          center[axis] = geometry.ProbLo(axis) +
                         (source.cell[axis] + .5) * geometry.CellSize(axis);
        interpolated += source.weight * basis(center);
      }
      Check(interpolated == basis(point), "dyadic multilinear basis");
    }
    if (d == 1)
      Check(stencil.sources[0].cell == amrex::IntVect(111, 96, 96) &&
                stencil.sources[0].weight == .25 &&
                stencil.sources[1].weight == .75,
            "L2 nonzero source outside patch");
    if (d < 3)
      point[d] -= .0625;
  }
}

} // namespace
int main(int argc, char** argv) {
  if (argc != 2)
    return 2;
  std::string const path = argv[1];
  int count = 1;
  amrex::Initialize(count, argv);
  {
    auto package = lbm3d::ReadCasePackage(path);
    CheckStencil();
    Check(!package.fwh.empty(), "manifest");
    for (auto const& entry : package.fwh) {
      std::vector<amrex::DistributionMapping> mapping;
      for (int l = 0; l < LevelCount(package); ++l)
        mapping.emplace_back(LevelBoxes(package, l));
      for (auto const& point :
           case_io::ReadFwhPoints(path, package, entry, mapping)) {
        auto const& stencil = point.stencil;
        for (int k = 0; k < stencil.count; ++k)
          Check(LevelBoxes(package, stencil.sources[k].level)
                    .contains(stencil.sources[k].cell),
                "missing source");
      }
    }
    amrex::Print() << "FWH_READ_OK " << package.version
                   << " surfaces=" << package.fwh.size() << "\n";
  }
  amrex::Finalize();
}
