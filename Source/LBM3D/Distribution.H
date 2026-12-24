#ifndef LBM3D_DISTRIBUTION_H_
#define LBM3D_DISTRIBUTION_H_

#include "D3Q19.H"

#include <AMReX_Array.H>
#include <AMReX_MultiFab.H>
#include <AMReX_GpuQualifiers.H>

#ifndef LBM_DISTRIBUTION_FP32
#error "LBM_DISTRIBUTION_FP32 must be set by the LBM3D build"
#endif
#if LBM_DISTRIBUTION_FP32 != 0 && LBM_DISTRIBUTION_FP32 != 1
#error "LBM_DISTRIBUTION_FP32 must be 0 or 1"
#endif

namespace lbm3d {

static_assert(sizeof(amrex::Real) == 8,
              "LBM3D requires FP64 arithmetic from AMReX");

#if LBM_DISTRIBUTION_FP32
using Population = float;
using DistributionFab = amrex::fMultiFab;
inline constexpr char const* population_representation = "rest_deviation";
#else
using Population = amrex::Real;
using DistributionFab = amrex::MultiFab;
inline constexpr char const* population_representation = "physical";
#endif
static_assert(sizeof(Population) == (LBM_DISTRIBUTION_FP32 ? 4 : 8),
              "distribution storage precision does not match build option");

namespace detail {
// Count valid cells on this rank only, without FAB ghosts or a reduction.
inline amrex::Long LocalValidCells(DistributionFab const& field) {
  amrex::Long cells = 0;
  auto const& boxes = field.boxArray();
  for (int index : field.IndexArray())
    cells += boxes[index].numPts();
  return cells;
}

// One immutable device record per level. Readers borrow it for one AA phase.
struct PopulationStencil {
  amrex::GpuArray<amrex::Real, d3q19::ndir> weights;
  amrex::GpuArray<int, d3q19::ndir> cx, cy, cz, opposite;
};
inline PopulationStencil MakePopulationStencil() {
  PopulationStencil s{};
  for (int q = 0; q < d3q19::ndir; ++q) {
    s.weights[q] = amrex::Real(d3q19::weight_numerators[q]) /
                   amrex::Real(d3q19::weight_denominator);
    s.cx[q] = d3q19::cx[q];
    s.cy[q] = d3q19::cy[q];
    s.cz[q] = d3q19::cz[q];
    s.opposite[q] = d3q19::opposite[q];
  }
  return s;
}
} // namespace detail

// Local payload, including ghosts. Reading the FAB descriptors requires
// neither a collective nor a device transfer. Excludes allocator padding.
template <class Field> std::size_t LocalFabBytes(Field const& field) {
  std::size_t bytes = 0;
  for (int local = 0; local < field.local_size(); ++local)
    bytes += field.atLocalIdx(local).nBytes();
  return bytes;
}

// The FP32 variant stores g_q = f_q - f_eq,q(rho=1, u=0) = f_q - w_q.
// Rest-equilibrium weights are equal for opposite D3Q19 directions, so AA
// reversal and compact halo exchange can operate directly on stored g_q.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
DecodePopulation(Population stored, amrex::Real rest_weight) noexcept {
#if LBM_DISTRIBUTION_FP32
  return static_cast<amrex::Real>(stored) + rest_weight;
#else
  (void)rest_weight;
  return stored;
#endif
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Population
EncodePopulation(amrex::Real physical, amrex::Real rest_weight) noexcept {
#if LBM_DISTRIBUTION_FP32
  return static_cast<Population>(physical - rest_weight);
#else
  (void)rest_weight;
  return physical;
#endif
}

} // namespace lbm3d

#endif
