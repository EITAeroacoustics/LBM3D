#ifndef LBM3D_TEST_OBSERVERS_H_
#define LBM3D_TEST_OBSERVERS_H_

#include "VelocityObserver.H"
#include <CasePackage.H>
#include <AMReX_ParmParse.H>
#include <memory>
#include <stdexcept>
#include <vector>

namespace lbm3d::test {
// Application-side registration stays out of the standalone solver consumer.
inline void
RegisterObservers(std::vector<std::unique_ptr<StepObserver>>& observers,
                  LoadedCasePackage const& package, bool timing) {
  // The external consumer shares the real preflight and execution path.
  // It reads one valid fluid cell, outside EB2 and pure-step timing runs.
  amrex::ParmParse test_input("test");
  if (test_input.contains("observer_cell")) {
    amrex::Vector<int> coord;
    test_input.getarr("observer_cell", coord);
    if (coord.size() != 4 || coord[0] < 0 || coord[0] >= LevelCount(package) ||
        package.has_surfels || timing)
      throw std::runtime_error("test.observer_cell requires level i j k on a "
                               "non-EB2 case without timing.");
    amrex::IntVect const cell(coord[1], coord[2], coord[3]);
    if (!LevelBoxes(package, coord[0]).contains(cell))
      throw std::runtime_error(
          "test.observer_cell is outside the requested level.");
    observers.push_back(std::make_unique<VelocityObserver>(coord[0], cell));
  }
}
} // namespace lbm3d::test
#endif
