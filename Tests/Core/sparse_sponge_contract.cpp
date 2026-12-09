#include <SpongeData.H>

#include <AMReX.H>

#include <cmath>
#include <limits>

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    amrex::Box const domain(amrex::IntVect(AMREX_D_DECL(0, 0, 0)),
                            amrex::IntVect(AMREX_D_DECL(15, 7, 7)));
    lbm3d::SpongeDefinition definition;
    definition.regions = {{amrex::Box(amrex::IntVect(AMREX_D_DECL(0, 0, 0)),
                                      amrex::IntVect(AMREX_D_DECL(3, 7, 7))),
                           0, false, 0.3},
                          {amrex::Box(amrex::IntVect(AMREX_D_DECL(0, 0, 0)),
                                      amrex::IntVect(AMREX_D_DECL(15, 3, 7))),
                           1, false, 0.4},
                          {amrex::Box(amrex::IntVect(AMREX_D_DECL(12, 0, 0)),
                                      amrex::IntVect(AMREX_D_DECL(15, 7, 7))),
                           0, true, 0.9}};
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        lbm3d::SpongeDefinitionValid(definition, domain),
        "Sparse sponge contract has an invalid fixture.");
    lbm3d::BoundaryConditions boundary;
    boundary.lo[0] = lbm3d::BoundaryCondition::VelocityInlet;
    boundary.hi[0] = lbm3d::BoundaryCondition::PressureOutlet;
    boundary.lo[1] = lbm3d::BoundaryCondition::FarField;
    boundary.hi[1] = lbm3d::BoundaryCondition::FarField;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        lbm3d::SpongeFacesMatchBoundary(definition, boundary),
        "Sponge fixture must cover only open boundary faces.");
    boundary.lo[1] = lbm3d::BoundaryCondition::Periodic;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !lbm3d::SpongeFacesMatchBoundary(definition, boundary),
        "A sponge region on a periodic face must be rejected.");
    auto invalid = definition;
    invalid.regions[0].cells.setSmall(1, 1);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !lbm3d::SpongeDefinitionValid(invalid, domain),
        "V17 sponge regions must span each boundary face.");
    invalid = definition;
    invalid.regions.push_back(invalid.regions[0]);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !lbm3d::SpongeDefinitionValid(invalid, domain),
        "V17 must not contain duplicate definitions of a face.");
    int const large_end = std::numeric_limits<int>::max() - 1;
    amrex::Box const large_domain(
        amrex::IntVect(AMREX_D_DECL(0, 0, 0)),
        amrex::IntVect(AMREX_D_DECL(large_end, 0, 0)));
    constexpr int large_width = 1'200'000'000;
    lbm3d::SpongeDefinition large_definition;
    large_definition.regions = {
        {amrex::Box(amrex::IntVect(AMREX_D_DECL(0, 0, 0)),
                    amrex::IntVect(AMREX_D_DECL(large_width - 1, 0, 0))),
         0, false, 0.3},
        {amrex::Box(
             amrex::IntVect(AMREX_D_DECL(large_end - large_width + 1, 0, 0)),
             amrex::IntVect(AMREX_D_DECL(large_end, 0, 0))),
         0, true, 0.3}};
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !lbm3d::SpongeDefinitionValid(large_definition, large_domain),
        "Opposite sponge widths must not overflow when they overlap.");
    auto close = [](double first, double second) {
      return std::abs(first - second) < 1.e-14;
    };
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        close(lbm3d::SpongeStrengthAt(definition, 0, 0, 3), 0.4) &&
            close(lbm3d::SpongeStrengthAt(definition, 0, 6, 3), 0.3) &&
            close(lbm3d::SpongeStrengthAt(definition, 6, 1, 3), 0.225) &&
            close(lbm3d::SpongeStrengthAt(definition, 6, 6, 3), 0.0),
        "Sparse sponge overlap must use only covering-face maxima.");
    amrex::BoxArray base(domain);
    base.maxSize(8);
    auto const layout = lbm3d::BuildSpongeLayout(base, definition);
    amrex::Long affected = 0;
    for (int k = 0; k <= 7; ++k) {
      for (int j = 0; j <= 7; ++j) {
        for (int i = 0; i <= 15; ++i) {
          affected += lbm3d::SpongeStrengthAt(definition, i, j, k) > 0.0;
        }
      }
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        layout.boxes.isDisjoint() && layout.boxes.numPts() == affected &&
            layout.boxes.size() == layout.parent_boxes.size(),
        "Sparse sponge boxes must cover each affected cell exactly once.");
  }
  amrex::Finalize();
  return 0;
}
