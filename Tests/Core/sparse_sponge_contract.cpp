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
    boundary.hi[0] = lbm3d::BoundaryCondition::DensityOutlet;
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
        "V24 sponge regions must span each boundary face.");
    invalid = definition;
    invalid.regions.push_back(invalid.regions[0]);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !lbm3d::SpongeDefinitionValid(invalid, domain),
        "V24 must not contain duplicate definitions of a face.");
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
        "Opposite sponge layers must leave an interior cell, even for large "
        "indices.");
    auto close = [](double first, double second) {
      return std::abs(first - second) < 1.e-14;
    };
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        close(lbm3d::SpongeStrengthAt(definition, 0, 0, 3), 0.4) &&
            close(lbm3d::SpongeStrengthAt(definition, 0, 6, 3), 0.3) &&
            close(lbm3d::SpongeStrengthAt(definition, 6, 1, 3), 0.225) &&
            close(lbm3d::SpongeStrengthAt(definition, 6, 6, 3), 0.0),
        "Sparse sponge overlap must use only covering-face maxima.");
    auto const face = [domain](int axis, bool upper, int width,
                               amrex::Real maximum) {
      amrex::Box cells = domain;
      if (upper) {
        cells.setSmall(axis, domain.bigEnd(axis) - width + 1);
      } else {
        cells.setBig(axis, domain.smallEnd(axis) + width - 1);
      }
      return lbm3d::SpongeRegion{cells, axis, upper, maximum};
    };
    lbm3d::SpongeDefinition six_faces;
    six_faces.regions = {face(0, false, 4, 0.3), face(0, true, 4, 0.9),
                         face(1, false, 4, 0.4), face(1, true, 2, 0.2),
                         face(2, false, 2, 0.5), face(2, true, 2, 0.6)};
    boundary.lo[1] = lbm3d::BoundaryCondition::FarField;
    boundary.lo[2] = lbm3d::BoundaryCondition::FarField;
    boundary.hi[2] = lbm3d::BoundaryCondition::FarField;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        lbm3d::SpongeDefinitionValid(six_faces, domain) &&
            lbm3d::SpongeFacesMatchBoundary(six_faces, boundary) &&
            close(lbm3d::SpongeStrengthAt(six_faces, 0, 0, 0), 0.5) &&
            close(lbm3d::SpongeStrengthAt(six_faces, 0, 0, 7), 0.6) &&
            close(lbm3d::SpongeStrengthAt(six_faces, 15, 7, 7), 0.9) &&
            close(lbm3d::SpongeStrengthAt(six_faces, 2, 6, 3),
                  std::sqrt(0.075 * 0.075 + 0.05 * 0.05)) &&
            close(lbm3d::SpongeStrengthAt(six_faces, 8, 4, 3), 0.0),
        "Six-face sponge must cap each overlap by its covering-face maximum.");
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
        layout.boxes.isDisjoint() && layout.boxes.numPts() == affected,
        "Sparse sponge boxes must cover each affected cell exactly once.");
    amrex::DistributionMapping const owners(base);
    auto check = [&](amrex::DistributionMapping const& partition) {
      auto const mapping = layout.Mapping(partition);
      for (int i = 0; i < layout.boxes.size(); ++i) {
        int parent = -1;
        for (int b = 0; b < base.size(); ++b) {
          if (base[b].contains(layout.boxes[i])) {
            AMREX_ALWAYS_ASSERT(parent < 0);
            parent = b;
          }
        }
        AMREX_ALWAYS_ASSERT(parent >= 0 && layout.ParentIndex(i) == parent &&
                            mapping[i] == partition[parent]);
      }
    };
    check(owners);
    auto shifted = owners.ProcessorMap();
    for (int& rank : shifted)
      rank = (rank + 1) % amrex::ParallelDescriptor::NProcs();
    check(amrex::DistributionMapping(shifted));
  }
  amrex::Finalize();
  return 0;
}
