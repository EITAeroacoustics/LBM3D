#ifndef LBM3D_INITIAL_MACRO_WRITER_H_
#define LBM3D_INITIAL_MACRO_WRITER_H_

#include <CaseData.H>

#include <AMReX_Geometry.H>
#include <AMReX_Loop.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>

#include <type_traits>

namespace lbm3d {

// The case supplies rho and velocity on valid cells of the four-component
// initial macro field. D3Q19 conversion belongs to the solver. Fill invokes
// one shared, read-only cell callback on host OpenMP threads; it must be
// deterministic and safe for concurrent calls.
class InitialMacroWriter {
public:
  InitialMacroWriter(amrex::MultiFab& macro_field, amrex::Geometry const& geom)
      : m_macro_field(macro_field), m_geom(geom) {}

  amrex::Geometry const& Geom() const { return m_geom; }
  bool IsFilled() const { return m_filled; }

  template <typename MacroAtCell> void Fill(MacroAtCell macro_at_cell) {
    static_assert(
        std::is_nothrow_invocable_v<MacroAtCell const&, int, int, int>,
        "Initial macro cell callbacks must be const-callable and noexcept.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !m_filled, "InitialMacroWriter::Fill must be called exactly once.");
    m_filled = true;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_macro_field.nComp() == 4 &&
            m_macro_field.nGrowVect() == amrex::IntVect(0),
        "Initial macro field requires four components and no ghost cells.");
    MacroAtCell const& callback = macro_at_cell;
    // One OpenMP team traverses all tiles, so small grid boxes do not create a
    // separate parallel region for each box.
#pragma omp parallel
    for (amrex::MFIter mfi(m_macro_field, true); mfi.isValid(); ++mfi) {
      auto const field = m_macro_field.array(mfi);
      amrex::LoopConcurrentOnCpu(mfi.tilebox(),
                                 [&](int i, int j, int k) noexcept {
                                   auto const macro = callback(i, j, k);
                                   field(i, j, k, 0) = macro.rho;
                                   field(i, j, k, 1) = macro.ux;
                                   field(i, j, k, 2) = macro.uy;
                                   field(i, j, k, 3) = macro.uz;
                                 });
    }
  }

private:
  amrex::MultiFab& m_macro_field;
  amrex::Geometry const& m_geom;
  bool m_filled = false;
};

} // namespace lbm3d

#endif
