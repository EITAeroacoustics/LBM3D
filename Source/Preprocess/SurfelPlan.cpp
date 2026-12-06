#include "SurfelPlan.H"

#include <D3Q19.H>

#include <algorithm>
#include <cmath>
#include <tuple>
#include <utility>

namespace lbm3d::preprocess {

std::vector<DirectionalSurfel>
BuildDirectionalSurfels(std::vector<SurfelRecord> const& surfels,
                        Point3 const& domain_lower, Point3 const& cell_size,
                        SurfelTolerances const& tolerances) {
  std::vector<DirectionalSurfel> plan;
  for (SurfelRecord const& surfel : surfels) {
    for (int q = 1; q < d3q19::ndir; ++q) {
      std::array<int, 3> const direction{d3q19::cx[q], d3q19::cy[q],
                                         d3q19::cz[q]};
      Point3 sweep{};
      double approach = 0.0;
      double sweep_squared = 0.0;
      for (int d = 0; d < 3; ++d) {
        sweep[d] = -direction[d] * cell_size[d];
        approach += sweep[d] * surfel.geometry.normal[d];
        sweep_squared += sweep[d] * sweep[d];
      }
      if (approach <= tolerances.grazing_fraction * std::sqrt(sweep_squared)) {
        continue;
      }
      DirectionalSurfel directional{surfel.triangle_id,
                                    surfel.cell,
                                    q,
                                    surfel.geometry.centroid,
                                    surfel.geometry.normal,
                                    surfel.geometry.area,
                                    {}};
      std::array<int, 3> first{};
      std::array<int, 3> last{};
      for (int d = 0; d < 3; ++d) {
        first[d] = direction[d] > 0 ? -1 : 0;
        last[d] = direction[d] < 0 ? 1 : 0;
      }
      for (int k = first[2]; k <= last[2]; ++k) {
        for (int j = first[1]; j <= last[1]; ++j) {
          for (int i = first[0]; i <= last[0]; ++i) {
            std::array<int, 3> const cell{
                surfel.cell[0] + i, surfel.cell[1] + j, surfel.cell[2] + k};
            VoxelBox voxel;
            for (int d = 0; d < 3; ++d) {
              voxel.lower[d] = domain_lower[d] + cell[d] * cell_size[d];
              voxel.upper[d] = voxel.lower[d] + cell_size[d];
            }
            VolumeMoment const moment = SweptSurfelVoxelMoment(
                surfel.geometry, sweep, voxel, tolerances);
            if (moment.volume > 0.0) {
              directional.supports.push_back({cell, moment});
            }
          }
        }
      }
      if (!directional.supports.empty()) {
        plan.push_back(std::move(directional));
      }
    }
  }
  std::sort(
      plan.begin(), plan.end(),
      [](DirectionalSurfel const& a, DirectionalSurfel const& b) {
        return std::tie(a.triangle_id, a.surfel_cell, a.incoming_direction) <
               std::tie(b.triangle_id, b.surfel_cell, b.incoming_direction);
      });
  return plan;
}

} // namespace lbm3d::preprocess
