#include "TGVProblem.H"
#include <TaylorGreenVortex.H>
#include <D3Q19.H>
#include <Equilibrium.H>

#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParmParse.H>

#include <cmath>

namespace tgv3d {

namespace {

void Initialize(lbm3d::DistributionFab& distribution,
                amrex::Geometry const& geom,
                amrex::Real u0)
{
    const auto problo = geom.ProbLoArray();
    const auto probhi = geom.ProbHiArray();
    const auto dx = geom.CellSizeArray();

    amrex::GpuArray<amrex::Real, 19> weights{};
    amrex::GpuArray<int, 19> cx{};
    amrex::GpuArray<int, 19> cy{};
    amrex::GpuArray<int, 19> cz{};
    for (int q = 0; q < 19; ++q) {
        weights[q] = amrex::Real(lbm3d::d3q19::weight_numerators[q]) /
                     amrex::Real(36.0);
        cx[q] = lbm3d::d3q19::cx[q];
        cy[q] = lbm3d::d3q19::cy[q];
        cz[q] = lbm3d::d3q19::cz[q];
    }

    for (amrex::MFIter mfi(distribution, false); mfi.isValid(); ++mfi) {
        auto const f = distribution[mfi].array();
        const auto& box = mfi.validbox();

        amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            auto const initial =
                tgv3d::InitializeCell(i, j, k, problo, probhi, dx, u0);
            for (int q = 0; q < 19; ++q) {
                amrex::Real const equilibrium = lbm3d::Equilibrium(
                    weights[q], cx[q], cy[q], cz[q], initial.rho,
                    initial.ux, initial.uy, initial.uz);
                f(i, j, k, q) =
                    lbm3d::EncodePopulation(equilibrium, weights[q]);
            }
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
    return [u0](lbm3d::DistributionFab& distribution,
                amrex::Geometry const& geom) {
        Initialize(distribution, geom, u0);
    };
}

} // namespace tgv3d
