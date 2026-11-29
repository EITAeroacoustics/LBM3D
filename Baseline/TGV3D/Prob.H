#ifndef LBM3D_BASELINE_TGV3D_PROB_H_
#define LBM3D_BASELINE_TGV3D_PROB_H_

#include "../../Benchmarks/TGV3D/Prob.H"

// The upstream core passes a vorticity array and viscosity to initdata.
// The TGV initial field uses neither; its baseline amplitude is fixed at 0.02.
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
void initdata(int i, int j, int k,
              amrex::Array4<amrex::Real> const& rho,
              amrex::Array4<amrex::Real> const& ux,
              amrex::Array4<amrex::Real> const& uy,
              amrex::Array4<amrex::Real> const& uz,
              amrex::Array4<amrex::Real> const& vor,
              amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& prob_lo,
              amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& prob_hi,
              amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> const& dx,
              amrex::Real nu)
{
    amrex::ignore_unused(vor, nu);
    initdata(i, j, k, rho, ux, uy, uz, prob_lo, prob_hi, dx,
             amrex::Real(0.02));
}

#endif
