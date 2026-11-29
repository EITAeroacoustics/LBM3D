#include "TGVProblem.H"
#include <TaylorGreenVortex.H>

#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParmParse.H>

#include <cmath>

namespace tgv3d {

namespace {

void Initialize(amrex::MultiFab& macro, amrex::Geometry const& geom,
                amrex::Real u0)
{
    const auto problo = geom.ProbLoArray();
    const auto probhi = geom.ProbHiArray();
    const auto dx = geom.CellSizeArray();

    for (amrex::MFIter mfi(macro, false); mfi.isValid(); ++mfi) {
        auto rho = macro[mfi].array(0);
        auto u = macro[mfi].array(1);
        auto v = macro[mfi].array(2);
        auto w = macro[mfi].array(3);
        const auto& box = mfi.validbox();

        amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            tgv3d::InitializeCell(i, j, k, rho, u, v, w,
                                  problo, probhi, dx, u0);
        });
    }
}

} // namespace

lbm3d::ProblemInit MakeInitializer()
{
    amrex::Real u0 = 0.02;
    amrex::ParmParse("tgv").query("U0", u0);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::isfinite(u0),
        "tgv.U0 must be finite.");
    return [u0](amrex::MultiFab& macro, amrex::Geometry const& geom) {
        Initialize(macro, geom, u0);
    };
}

} // namespace tgv3d
