#ifndef LBM3D_INITIAL_MACRO_WRITER_H_
#define LBM3D_INITIAL_MACRO_WRITER_H_

#include <AMReX_Geometry.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>

namespace lbm3d {

// The case supplies rho and velocity on valid cells of the four-component
// initial macro field. D3Q19 conversion belongs to the solver.
class InitialMacroWriter {
public:
  InitialMacroWriter(amrex::MultiFab& macro_field, amrex::Geometry const& geom)
      : m_macro_field(macro_field), m_geom(geom) {}

  amrex::Geometry const& Geom() const { return m_geom; }
  bool IsFilled() const { return m_filled; }

  template <typename MacroAtCell> void Fill(MacroAtCell macro_at_cell) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !m_filled, "InitialMacroWriter::Fill must be called exactly once.");
    m_filled = true;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_macro_field.nComp() == 4 && m_macro_field.nGrow() == 0,
        "Initial macro field requires four components and no ghost cells.");
    for (amrex::MFIter mfi(m_macro_field, false); mfi.isValid(); ++mfi) {
      auto const field = m_macro_field[mfi].array();
      auto const& box = mfi.validbox();
#pragma omp parallel for collapse(2)
      for (int k = box.smallEnd(2); k <= box.bigEnd(2); ++k) {
        for (int j = box.smallEnd(1); j <= box.bigEnd(1); ++j) {
          for (int i = box.smallEnd(0); i <= box.bigEnd(0); ++i) {
            auto const macro = macro_at_cell(i, j, k);
            field(i, j, k, 0) = macro.rho;
            field(i, j, k, 1) = macro.ux;
            field(i, j, k, 2) = macro.uy;
            field(i, j, k, 3) = macro.uz;
          }
        }
      }
    }
  }

private:
  amrex::MultiFab& m_macro_field;
  amrex::Geometry const& m_geom;
  bool m_filled = false;
};

} // namespace lbm3d

#endif
