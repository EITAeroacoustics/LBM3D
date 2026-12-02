#include "SurfelRoutes.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

namespace lbm3d::ibm {

std::vector<SurfelSupportRoute>
BuildSurfelRoutes(std::vector<SurfelBoxData> const& local_boxes,
                  amrex::BoxArray const& boxes,
                  amrex::DistributionMapping const& mapping) {
  std::vector<SurfelSupportRoute> routes;
  int const rank = amrex::ParallelDescriptor::MyProc();
  for (int local_box = 0; local_box < local_boxes.size(); ++local_box) {
    SurfelBoxData const& box = local_boxes[local_box];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        box.box_id >= 0 && box.box_id < boxes.size() &&
            mapping[box.box_id] == rank,
        "Surfel box must belong to the current rank mapping.");
    for (int direction = 0; direction < box.directions.size(); ++direction) {
      auto const& supports = box.directions[direction].supports;
      for (int support = 0; support < supports.size(); ++support) {
        auto const& cell = supports[support].source_cell;
        amrex::IntVect const index(AMREX_D_DECL(cell[0], cell[1], cell[2]));
        auto const intersections =
            boxes.intersections(amrex::Box(index, index));
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            intersections.size() == 1,
            "Surfel support must lie in exactly one valid grid box.");
        int const source_box = intersections.front().first;
        routes.push_back(
            {local_box, direction, support, source_box, mapping[source_box]});
      }
    }
  }
  return routes;
}

} // namespace lbm3d::ibm
