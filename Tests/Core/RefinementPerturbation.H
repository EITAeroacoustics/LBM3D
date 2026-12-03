#ifndef LBM3D_REFINEMENT_PERTURBATION_H_
#define LBM3D_REFINEMENT_PERTURBATION_H_

#include <AMReX_Geometry.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>

#include <cmath>
#include <string>

namespace lbm3d::test {

inline void AddInterfacePerturbation(amrex::MultiFab& macros,
                                     amrex::Geometry const& geometry,
                                     amrex::Box const& coarse_region,
                                     amrex::Real coarse_cell_width,
                                     std::string const& location) {
  if (location == "none") {
    return;
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      location == "face" || location == "edge" || location == "corner",
      "test.perturbation must be none, face, edge, or corner.");
  amrex::Real center[3];
  for (int d = 0; d < 3; ++d) {
    bool const on_lower_side = d == 0 || (d == 1 && location != "face") ||
                               (d == 2 && location == "corner");
    amrex::Real const coarse_index =
        on_lower_side
            ? static_cast<amrex::Real>(coarse_region.smallEnd(d))
            : 0.5 * (coarse_region.smallEnd(d) + coarse_region.bigEnd(d) + 1);
    center[d] = geometry.ProbLo(d) + coarse_index * coarse_cell_width;
  }
  amrex::Real const width = 2.0 * coarse_cell_width;
  for (amrex::MFIter mfi(macros, false); mfi.isValid(); ++mfi) {
    auto field = macros.array(mfi);
    auto const& box = mfi.validbox();
    for (int k = box.smallEnd(2); k <= box.bigEnd(2); ++k) {
      for (int j = box.smallEnd(1); j <= box.bigEnd(1); ++j) {
        for (int i = box.smallEnd(0); i <= box.bigEnd(0); ++i) {
          int const index[3] = {i, j, k};
          amrex::Real distance_squared = 0.0;
          for (int d = 0; d < 3; ++d) {
            amrex::Real const coordinate =
                geometry.ProbLo(d) + (index[d] + 0.5) * geometry.CellSize(d);
            amrex::Real const displacement = coordinate - center[d];
            distance_squared += displacement * displacement;
          }
          amrex::Real const bump =
              0.003 * std::exp(-0.5 * distance_squared / (width * width));
          field(i, j, k, 0) += bump;
          field(i, j, k, 1) += bump;
          field(i, j, k, 2) -= 0.7 * bump;
          field(i, j, k, 3) += 0.4 * bump;
        }
      }
    }
  }
}

} // namespace lbm3d::test

#endif
