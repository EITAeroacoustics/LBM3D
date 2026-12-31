#include "StateSummary.H"

#include <LBM3D.H>
#include <MetricReduction.H>
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_CompensatedSum.H>
#include <AMReX_ParReduce.H>
#include <AMReX_Print.H>

#include <mpi.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <iomanip>

namespace lbm3d {
namespace {

// Keep the established population IDs in FIELD_SUMMARY run records.
constexpr int first_population_summary_component = 6;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE std::uint64_t
FieldHash(amrex::Real value, int i, int j, int k, int comp) noexcept {
  std::uint64_t hash = std::bit_cast<std::uint64_t>(value);
  hash ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(i)) *
          0x9e3779b185ebca87ULL;
  hash ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(j)) *
          0xc2b2ae3d27d4eb4fULL;
  hash ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(k)) *
          0x165667b19e3779f9ULL;
  hash ^= static_cast<std::uint64_t>(comp) * 0x85ebca77c2b2ae63ULL;
  hash ^= hash >> 33;
  hash *= 0xff51afd7ed558ccdULL;
  hash ^= hash >> 33;
  hash *= 0xc4ceb9fe1a85ec53ULL;
  return hash ^ (hash >> 33);
}

using Real = amrex::Real;
using Word = unsigned long long;
#ifdef AMREX_USE_GPU
using Sum = Real;
#else
// CPU reduction lanes can each traverse many boxes. Carry their Kahan
// residuals through the local merges before the usual FP64 MPI reduction.
struct Sum {
  Real value, correction = 0;

  Sum(Real initial = 0) noexcept : value(initial) {}
  operator Real() const noexcept { return value; }
  Sum& operator+=(Sum const& other) noexcept {
    amrex::compensatedAdd(value, correction, other.value);
    if (other.correction != 0)
      amrex::compensatedAdd(value, correction, -other.correction);
    return *this;
  }
};
#endif
using Summary = amrex::GpuTuple<Sum, Sum, Real, Real, Word, Word>;
template <class... T> using Four = amrex::TypeList<T..., T..., T..., T...>;
template <template <class...> class List>
using Operations =
    List<amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpMin,
         amrex::ReduceOpMax, amrex::ReduceOpSum, amrex::ReduceOpSum>;

AMREX_GPU_DEVICE AMREX_FORCE_INLINE Summary Terms(Real value, int i, int j,
                                                  int k,
                                                  int component) noexcept {
  auto const hash = FieldHash(value, i, j, k, component);
  return {value, value * value, value, value, hash & 0xffffffffULL, hash >> 32};
}

struct Results {
  static constexpr int count = 4 + d3q19::ndir;
  Real sums[2 * count], minimum[count], maximum[count];
  Word hashes[2 * count];

  template <int offset = 0, class Tuple> void Set(int n, Tuple const& values) {
    sums[2 * n] = amrex::get<offset>(values);
    sums[2 * n + 1] = amrex::get<offset + 1>(values);
    minimum[n] = amrex::get<offset + 2>(values);
    maximum[n] = amrex::get<offset + 3>(values);
    hashes[2 * n] = amrex::get<offset + 4>(values);
    hashes[2 * n + 1] = amrex::get<offset + 5>(values);
  }
  void Print() {
    detail::ReduceMetrics(MPI_SUM, sums);
    detail::ReduceMetrics(MPI_MIN, minimum);
    detail::ReduceMetrics(MPI_MAX, maximum);
    detail::ReduceMetrics(MPI_SUM, hashes);
    for (int n = 0; n < count; ++n) {
      int const output_comp =
          n < 4 ? n : first_population_summary_component + n - 4;
      amrex::Print() << std::setprecision(17)
                     << "FIELD_SUMMARY lev=0 comp=" << output_comp
                     << " sum=" << sums[2 * n]
                     << " norm2=" << std::sqrt(sums[2 * n + 1])
                     << " min=" << minimum[n] << " max=" << maximum[n]
                     << " hash0=" << hashes[2 * n]
                     << " hash1=" << hashes[2 * n + 1] << '\n';
    }
  }
};
} // namespace

void PrintStateSummary(LBM3D const& solver) {
  auto const& f = solver.DistributionState();
  auto const physical = solver.MakePhysicalPopulationReader();
  auto const arrays = f.const_arrays();
  Results results{};
  // Share one decoded cell across the four moments. Keep the direct
  // population reductions small instead of materializing a macro field.
  auto const macro = amrex::ParReduce(
      Operations<Four>{}, Four<Sum, Sum, Real, Real, Word, Word>{}, f,
      amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept {
        auto const m = physical.ReadMoments(arrays[box], box, i, j, k);
        return amrex::TupleCat(Terms(m.rho, i, j, k, 0),
                               Terms(m.ux, i, j, k, 1), Terms(m.uy, i, j, k, 2),
                               Terms(m.uz, i, j, k, 3));
      });
  results.Set<0>(0, macro);
  results.Set<6>(1, macro);
  results.Set<12>(2, macro);
  results.Set<18>(3, macro);
  for (int q = 0; q < d3q19::ndir; ++q) {
    auto const link = amrex::ParReduce(
        Operations<amrex::TypeList>{},
        amrex::TypeList<Sum, Sum, Real, Real, Word, Word>{}, f,
        amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept {
          return Terms(physical.Read(arrays[box], i, j, k, q), i, j, k,
                       first_population_summary_component + q);
        });
    results.Set(4 + q, link);
  }
  results.Print();
}

} // namespace lbm3d
