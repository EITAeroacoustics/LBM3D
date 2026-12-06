#ifndef LBM3D_IBM_SURFEL_SURFACE_CENTER_H_
#define LBM3D_IBM_SURFEL_SURFACE_CENTER_H_

#include <SurfelPackage.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <array>
#include <cstdint>
#include <set>
#include <utility>
#include <vector>

namespace lbm3d::ibm {

inline std::array<double, 3>
ComputeSurfelSurfaceCenter(std::vector<SurfelBoxData> const& local_boxes) {
  std::set<std::pair<std::uint64_t, std::array<int, 3>>> seen;
  double area_and_moments[4]{};
  for (auto const& box : local_boxes) {
    for (auto const& direction : box.directions) {
      if (!seen.emplace(direction.triangle_id, direction.surfel_cell).second) {
        continue;
      }
      area_and_moments[0] += direction.area;
      for (int axis = 0; axis < 3; ++axis) {
        area_and_moments[axis + 1] += direction.area * direction.centroid[axis];
      }
    }
  }
  amrex::ParallelDescriptor::ReduceRealSum(area_and_moments, 4);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(area_and_moments[0] > 0.0,
                                   "Surfel surface has no positive area.");
  return {area_and_moments[1] / area_and_moments[0],
          area_and_moments[2] / area_and_moments[0],
          area_and_moments[3] / area_and_moments[0]};
}

} // namespace lbm3d::ibm

#endif
