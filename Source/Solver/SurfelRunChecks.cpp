#include "SurfelRunChecks.H"

#include <SurfelPackage.H>

#include <AMReX.H>

#include <array>
#include <cstdint>
#include <limits>

namespace lbm3d {

void ValidateSurfelSpongeSeparation(std::vector<SurfelBoxData> const& boxes,
                                    amrex::Box const& domain, int inlet_width,
                                    int outlet_width, int level) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      inlet_width >= 0 && outlet_width >= 0 && level >= 0 &&
          level < std::numeric_limits<int>::digits,
      "Surfel sponge widths must be nonnegative and the refinement level "
      "must fit the solver's int step count.");
  std::int64_t const scale = std::int64_t{1} << level;
  std::int64_t const inlet_cells = scale * inlet_width;
  std::int64_t const outlet_cells = scale * outlet_width;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      inlet_cells + outlet_cells < domain.length(0),
      "Case sponge widths must leave a nonempty undamped x region.");
  if (inlet_cells == 0 && outlet_cells == 0) {
    return;
  }
  std::int64_t const first_undamped =
      std::int64_t{domain.smallEnd(0)} + inlet_cells;
  std::int64_t const last_undamped =
      std::int64_t{domain.bigEnd(0)} - outlet_cells;
  auto check = [&](std::array<int, 3> const& cell) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        (inlet_cells == 0 || cell[0] > first_undamped) &&
            (outlet_cells == 0 || cell[0] < last_undamped),
        "Surfel geometry must stay one level cell outside the x sponge.");
  };
  for (auto const& box : boxes) {
    for (auto const& fluid_cell : box.fluid_cells) {
      check(fluid_cell.cell);
    }
    for (auto const& direction : box.directions) {
      check(direction.surfel_cell);
      for (auto const& support : direction.supports) {
        check(support.source_cell);
      }
    }
  }
}

} // namespace lbm3d
