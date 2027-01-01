#ifndef LBM3D_SLIDING_PGRAM_COLLISION_H_
#define LBM3D_SLIDING_PGRAM_COLLISION_H_

#include <AMReX_GpuQualifiers.H>
#include <cfloat>

namespace lbm3d::sliding::pgram {

// All inputs and outputs are particle amounts, not densities or AA slots.
// inA travels A -> interface, inB travels B -> interface. The two half
// spaces use the same opposite velocity pair and identical swept volume.
struct PgramPair {
  double toA, toB;
};

// Li (2012), (3.12) with (5.6): evenEq = V*(feq_i + feq_opposite).
// This is the *uncorrected* interface collision, not a transport rule.
AMREX_GPU_HOST_DEVICE inline PgramPair initialOutgoing(double inA, double inB,
                                                       double evenEq) noexcept {
  return {evenEq - inA, evenEq - inB};
}

// Matched, stationary lattices only. The mass defect is shared equally.
// The same correction on both sides preserves pair momentum. In exact
// arithmetic delta = inA+inB-evenEq, hence toA=inB and toB=inA even for
// nonequilibrium data. Evaluate the small differences before summing.
AMREX_GPU_HOST_DEVICE inline PgramPair
transparentAligned(double inA, double inB, double evenEq) noexcept {
  auto const raw = initialOutgoing(inA, inB, evenEq);
  double const delta = .5 * ((inB - raw.toA) + (inA - raw.toB));
  return {raw.toA + delta, raw.toB + delta};
}

enum class Scatter { S0, S1, S2 };

// share=v/V, v=intersection volume. S1 uses the direction q leaving the
// interface, cDotMean=c_q.u_mean, cDotDelta=c_q.(u_k-u_mean), with u_mean
// volume weighted over this Pgram. S2 is an alternative affine density
// correction grad(f_q).(x_k-x_mean) at the *intersection* centroid. Caller
// must use one common gradient and remove the volume mean in both modes.
AMREX_GPU_HOST_DEVICE inline double scatter(Scatter mode, double share,
                                            double outgoing, double v,
                                            double rho, double w,
                                            double cDotMean, double cDotDelta,
                                            double affineDelta) noexcept {
  double const base = share * outgoing;
  if (mode == Scatter::S0)
    return base;
  double const delta = mode == Scatter::S1
                           ? 3 * rho * w * (1 + 3 * cDotMean) * cDotDelta
                           : affineDelta;
  return base + v * delta;
}

// D3Q19 outgoing half-space on an axis-aligned plane. Every direction
// has unit normal speed in the outgoing basis. Tangential velocities are
// (0,0),(+/-1,0),(0,+/-1), so positive amounts require a strict diamond.
// Feasibility alone does not imply positivity of any particular scatter.
AMREX_GPU_HOST_DEVICE inline bool feasibleFace(double mass, double normal,
                                               double t1, double t2) noexcept {
  double const d = normal - mass;
  return mass > 0 && mass <= DBL_MAX &&
         (d < 0 ? -d : d) <= 16 * DBL_EPSILON * mass &&
         (t1 < 0 ? -t1 : t1) + (t2 < 0 ? -t2 : t2) < mass;
}

} // namespace lbm3d::sliding::pgram
#endif
