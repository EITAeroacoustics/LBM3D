#include <cstdint>
#include <cstring>
#include <cmath>
#include <iomanip>
#include <limits>

#include <AMReX.H>
#include <AMReX_Math.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_ParmParse.H>

#include <Driver.H>
#include <D3Q19.H>
#include <Moments.H>
#include "TGVProblem.H"

namespace {

struct D3Q19Stencil {
  amrex::GpuArray<amrex::Real, 19> weight{};
  amrex::GpuArray<int, 19> cx{};
  amrex::GpuArray<int, 19> cy{};
  amrex::GpuArray<int, 19> cz{};
  amrex::GpuArray<int, 19> opposite{};
};

D3Q19Stencil MakeD3Q19Stencil() {
  D3Q19Stencil result;
  for (int q = 0; q < 19; ++q) {
    result.weight[q] = amrex::Real(lbm3d::d3q19::weight_numerators[q]) /
                       amrex::Real(36.0);
    result.cx[q] = lbm3d::d3q19::cx[q];
    result.cy[q] = lbm3d::d3q19::cy[q];
    result.cz[q] = lbm3d::d3q19::cz[q];
    result.opposite[q] = lbm3d::d3q19::opposite[q];
  }
  return result;
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
void ReadPopulations(amrex::Array4<lbm3d::Population const> const& f,
                     int i, int j, int k, D3Q19Stencil const& stencil,
                     bool flipped, amrex::Real* values) noexcept {
  for (int q = 0; q < 19; ++q) {
    auto const stored = flipped
        ? f(i - stencil.cx[q], j - stencil.cy[q], k - stencil.cz[q],
            stencil.opposite[q])
        : f(i, j, k, q);
    values[q] = lbm3d::DecodePopulation(stored, stencil.weight[q]);
  }
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
lbm3d::Moments CellMoments(
    amrex::Array4<lbm3d::Population const> const& f,
    int i, int j, int k, D3Q19Stencil const& stencil,
    bool flipped) noexcept {
  amrex::Real values[19];
  ReadPopulations(f, i, j, k, stencil, flipped, values);
  return lbm3d::ComputeMoments(values, stencil.cx, stencil.cy, stencil.cz);
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
amrex::Real MomentComponent(lbm3d::Moments const& moments,
                            int component) noexcept {
  if (component == 0) { return moments.rho; }
  if (component == 1) { return moments.ux; }
  if (component == 2) { return moments.uy; }
  return moments.uz;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
std::uint64_t value_bits(amrex::Real value) noexcept {
  const double number = static_cast<double>(value);
#if defined(__CUDA_ARCH__)
  return static_cast<std::uint64_t>(__double_as_longlong(number));
#else
  std::uint64_t bits;
  std::memcpy(&bits, &number, sizeof(bits));
  return bits;
#endif
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
std::uint64_t field_hash(amrex::Real value, int i, int j, int k,
                         int comp) noexcept {
  std::uint64_t hash = value_bits(value);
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

void PrintFieldSummary(lbm3d::DistributionFab const& field, int source_comp,
                       int output_comp, D3Q19Stencil const& stencil,
                       bool flipped) {
  auto const arrays = field.const_arrays();
  auto const values = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum,
                      amrex::ReduceOpMin, amrex::ReduceOpMax>{},
      amrex::TypeList<amrex::Real, amrex::Real,
                      amrex::Real, amrex::Real>{},
      field, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
          -> amrex::GpuTuple<amrex::Real, amrex::Real,
                             amrex::Real, amrex::Real> {
        auto const stored = flipped
            ? arrays[box](i - stencil.cx[source_comp],
                          j - stencil.cy[source_comp],
                          k - stencil.cz[source_comp],
                          stencil.opposite[source_comp])
            : arrays[box](i, j, k, source_comp);
        amrex::Real const value = lbm3d::DecodePopulation(
            stored, stencil.weight[source_comp]);
        return {value, value * value, value, value};
      });
  amrex::Real sum = amrex::get<0>(values);
  amrex::Real squares = amrex::get<1>(values);
  amrex::Real minimum = amrex::get<2>(values);
  amrex::Real maximum = amrex::get<3>(values);
  MPI_Comm const comm = amrex::ParallelContext::CommunicatorSub();
  auto const real_type =
      amrex::ParallelDescriptor::Mpi_typemap<amrex::Real>::type();
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &sum, 1, real_type,
                               MPI_SUM, comm));
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &squares, 1, real_type,
                               MPI_SUM, comm));
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &minimum, 1, real_type,
                               MPI_MIN, comm));
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &maximum, 1, real_type,
                               MPI_MAX, comm));
  // Use the plotfile component number in the coordinate-sensitive hash.
  auto const fingerprint = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum>{},
      amrex::TypeList<unsigned long long, unsigned long long>{},
      field, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
          -> amrex::GpuTuple<unsigned long long, unsigned long long> {
        amrex::Real value;
        if (flipped) {
          int const sx = stencil.cx[source_comp];
          int const sy = stencil.cy[source_comp];
          int const sz = stencil.cz[source_comp];
          value = lbm3d::DecodePopulation(
              arrays[box](i - sx, j - sy, k - sz,
                          stencil.opposite[source_comp]),
              stencil.weight[source_comp]);
        } else {
          value = lbm3d::DecodePopulation(
              arrays[box](i, j, k, source_comp),
              stencil.weight[source_comp]);
        }
        const auto hash = field_hash(value, i, j, k, output_comp);
        return {hash & 0xffffffffULL, hash >> 32};
      });
  unsigned long long hashes[2] = {amrex::get<0>(fingerprint),
                                  amrex::get<1>(fingerprint)};
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, hashes, 2,
                               MPI_UNSIGNED_LONG_LONG, MPI_SUM,
                               amrex::ParallelContext::CommunicatorSub()));
  amrex::Print() << std::setprecision(17)
                 << "FIELD_SUMMARY lev=0 comp=" << output_comp
                 << " sum=" << sum << " norm2=" << std::sqrt(squares)
                 << " min=" << minimum << " max=" << maximum
                 << " hash0=" << hashes[0] << " hash1=" << hashes[1]
                 << '\n';
}

void PrintMacroSummary(lbm3d::DistributionFab const& f, int component,
                       D3Q19Stencil const& stencil, bool flipped) {
  auto const arrays = f.const_arrays();
  auto const values = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum,
                      amrex::ReduceOpMin, amrex::ReduceOpMax>{},
      amrex::TypeList<amrex::Real, amrex::Real,
                      amrex::Real, amrex::Real>{},
      f, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
          -> amrex::GpuTuple<amrex::Real, amrex::Real,
                             amrex::Real, amrex::Real> {
        auto const moments =
            CellMoments(arrays[box], i, j, k, stencil, flipped);
        amrex::Real const value = MomentComponent(moments, component);
        return {value, value * value, value, value};
      });
  amrex::Real sum = amrex::get<0>(values);
  amrex::Real squares = amrex::get<1>(values);
  amrex::Real minimum = amrex::get<2>(values);
  amrex::Real maximum = amrex::get<3>(values);
  MPI_Comm const comm = amrex::ParallelContext::CommunicatorSub();
  auto const real_type =
      amrex::ParallelDescriptor::Mpi_typemap<amrex::Real>::type();
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &sum, 1, real_type,
                               MPI_SUM, comm));
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &squares, 1, real_type,
                               MPI_SUM, comm));
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &minimum, 1, real_type,
                               MPI_MIN, comm));
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &maximum, 1, real_type,
                               MPI_MAX, comm));
  auto const fingerprint = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum>{},
      amrex::TypeList<unsigned long long, unsigned long long>{},
      f, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
          -> amrex::GpuTuple<unsigned long long, unsigned long long> {
        auto const moments =
            CellMoments(arrays[box], i, j, k, stencil, flipped);
        auto const hash = field_hash(
            MomentComponent(moments, component), i, j, k, component);
        return {hash & 0xffffffffULL, hash >> 32};
      });
  unsigned long long hashes[2] = {amrex::get<0>(fingerprint),
                                  amrex::get<1>(fingerprint)};
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, hashes, 2,
                               MPI_UNSIGNED_LONG_LONG, MPI_SUM, comm));
  amrex::Print() << std::setprecision(17)
                 << "FIELD_SUMMARY lev=0 comp=" << component
                 << " sum=" << sum << " norm2=" << std::sqrt(squares)
                 << " min=" << minimum << " max=" << maximum
                 << " hash0=" << hashes[0] << " hash1=" << hashes[1]
                 << '\n';
}

void PrintOnlineTgvMetrics(lbm3d::LBM3D const& solver,
                           D3Q19Stencil const& stencil) {
  auto const& f = solver.DistributionState();
  auto const populations = f.const_arrays();
  bool const flipped = solver.IsAAFlipped();
  auto const reduced = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum,
                      amrex::ReduceOpMin, amrex::ReduceOpMin,
                      amrex::ReduceOpSum>{},
      amrex::TypeList<amrex::Real, amrex::Real, amrex::Real,
                      amrex::Real, unsigned long long>{},
      f, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
          -> amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Real,
                             amrex::Real, unsigned long long> {
        amrex::Real values[19];
        ReadPopulations(populations[box], i, j, k, stencil, flipped, values);
        auto const moments = lbm3d::ComputeMoments(
            values, stencil.cx, stencil.cy, stencil.cz);
        amrex::Real const r = moments.rho;
        amrex::Real const ux = moments.ux;
        amrex::Real const uy = moments.uy;
        amrex::Real const uz = moments.uz;
        unsigned long long bad =
            !(amrex::Math::isfinite(r) && amrex::Math::isfinite(ux) &&
              amrex::Math::isfinite(uy) && amrex::Math::isfinite(uz));
        amrex::Real min_f = std::numeric_limits<amrex::Real>::max();
        for (int q = 0; q < 19; ++q) {
          amrex::Real const fq = values[q];
          if (amrex::Math::isfinite(fq)) {
            min_f = amrex::min(min_f, fq);
          } else {
            ++bad;
          }
        }
        amrex::Real const mass =
            amrex::Math::isfinite(r) ? r : amrex::Real(0.0);
        amrex::Real const kinetic = bad == 0
            ? amrex::Real(0.5) * r * (ux * ux + uy * uy + uz * uz)
            : amrex::Real(0.0);
        amrex::Real const min_rho = amrex::Math::isfinite(r)
            ? r : std::numeric_limits<amrex::Real>::max();
        return {mass, kinetic, min_rho, min_f, bad};
      });
  amrex::Real sums[2] = {amrex::get<0>(reduced), amrex::get<1>(reduced)};
  amrex::Real minimums[2] = {amrex::get<2>(reduced), amrex::get<3>(reduced)};
  unsigned long long nonfinite = amrex::get<4>(reduced);
  MPI_Comm const comm = amrex::ParallelContext::CommunicatorSub();
  auto const real_type =
      amrex::ParallelDescriptor::Mpi_typemap<amrex::Real>::type();
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, sums, 2, real_type,
                               MPI_SUM, comm));
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, minimums, 2, real_type,
                               MPI_MIN, comm));
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &nonfinite, 1,
                               MPI_UNSIGNED_LONG_LONG, MPI_SUM, comm));
  amrex::Real const cells =
      static_cast<amrex::Real>(solver.Geom(0).Domain().numPts());
  amrex::Print() << std::setprecision(17)
                 << "TGV_METRICS step=" << solver.Step()
                 << " time=" << solver.Time()
                 << " cells=" << solver.Geom(0).Domain().numPts()
                 << " mean_rho=" << sums[0] / cells
                 << " mean_kinetic=" << sums[1] / cells
                 << " nonfinite=" << nonfinite
                 << " min_rho=" << minimums[0]
                 << " min_f=" << minimums[1] << '\n';
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      nonfinite == 0 && minimums[0] > amrex::Real(0.0) &&
          minimums[1] > amrex::Real(0.0),
      "AA TGV has a nonfinite or nonpositive density or population.");
}

void PrintTgvMetrics(lbm3d::LBM3D const& solver,
                     D3Q19Stencil const& stencil) {
  double u0 = 0.02;
  amrex::ParmParse("tgv").query("U0", u0);
  constexpr double cs2 = 1.0 / 3.0;
  int const step = solver.Step();
  auto const& f = solver.DistributionState();
  auto const& geom = solver.Geom(0);
  auto const prob_lo = geom.ProbLoArray();
  auto const prob_hi = geom.ProbHiArray();
  auto const dx = geom.CellSizeArray();
  double const two_pi = 2.0 * amrex::Math::pi<double>();
  double const kx = two_pi / (static_cast<double>(prob_hi[0]) - prob_lo[0]);
  double const ky = two_pi / (static_cast<double>(prob_hi[1]) - prob_lo[1]);
  double const kz = two_pi / (static_cast<double>(prob_hi[2]) - prob_lo[2]);
  auto const populations = f.const_arrays();
  bool const flipped = solver.IsAAFlipped();
  auto const values = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum,
                      amrex::ReduceOpMax, amrex::ReduceOpSum>{},
      amrex::TypeList<double, double, double, unsigned long long>{},
      f, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
          -> amrex::GpuTuple<double, double, double, unsigned long long> {
        amrex::Real physical[19];
        ReadPopulations(populations[box], i, j, k, stencil,
                        flipped, physical);
        auto const moments = lbm3d::ComputeMoments(
            physical, stencil.cx, stencil.cy, stencil.cz);
        double const rho = static_cast<double>(moments.rho);
        double const ux = static_cast<double>(moments.ux);
        double const uy = static_cast<double>(moments.uy);
        double const uz = static_cast<double>(moments.uz);
        unsigned long long bad = 0;
        bad += !amrex::Math::isfinite(rho);
        bad += !amrex::Math::isfinite(ux);
        bad += !amrex::Math::isfinite(uy);
        bad += !amrex::Math::isfinite(uz);
        for (int q = 0; q < 19; ++q) {
          bad += !amrex::Math::isfinite(physical[q]);
        }
        double const kinetic =
            0.5 * rho * (ux * ux + uy * uy + uz * uz);
        double error = 0.0;
        if (step == 0) {
          double const x = static_cast<double>(prob_lo[0]) +
                           (i + 0.5) * static_cast<double>(dx[0]);
          double const y = static_cast<double>(prob_lo[1]) +
                           (j + 0.5) * static_cast<double>(dx[1]);
          double const z = static_cast<double>(prob_lo[2]) +
                           (k + 0.5) * static_cast<double>(dx[2]);
          auto const sx = amrex::Math::sincos(kx * x);
          auto const sy = amrex::Math::sincos(ky * y);
          auto const sz = amrex::Math::sincos(kz * z);
          double const expected_ux =
              u0 * sx.first * sy.second * sz.second;
          double const expected_uy =
              -u0 * sx.second * sy.first * sz.second;
          double const pressure = u0 * u0 / 16.0 *
              (amrex::Math::sincos(2.0 * kx * x).second +
               amrex::Math::sincos(2.0 * ky * y).second) *
              (amrex::Math::sincos(2.0 * kz * z).second + 2.0);
          double const expected_rho = 1.0 + pressure / cs2;
          error = amrex::max(amrex::Math::abs(rho - expected_rho),
                            amrex::Math::abs(ux - expected_ux));
          error = amrex::max(error,
                             amrex::Math::abs(uy - expected_uy));
          error = amrex::max(error, amrex::Math::abs(uz));
        }
        return {rho, kinetic, error, bad};
      });
  double sums[2] = {amrex::get<0>(values), amrex::get<1>(values)};
  double init_error = amrex::get<2>(values);
  unsigned long long bad_count = amrex::get<3>(values);
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM,
                               amrex::ParallelContext::CommunicatorSub()));
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &init_error, 1, MPI_DOUBLE,
                               MPI_MAX,
                               amrex::ParallelContext::CommunicatorSub()));
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &bad_count, 1,
                               MPI_UNSIGNED_LONG_LONG, MPI_SUM,
                               amrex::ParallelContext::CommunicatorSub()));
  auto const cells = geom.Domain().numPts();
  amrex::Print() << "TGV_PRECISION real_bytes=" << sizeof(amrex::Real) << '\n';
  amrex::Print() << std::setprecision(17)
                 << "TGV_METRICS step=" << step
                 << " time=" << solver.Time()
                 << " cells=" << cells
                 << " mean_rho=" << sums[0] / static_cast<double>(cells)
                 << " mean_kinetic=" << sums[1] / static_cast<double>(cells)
                 << " init_linf=" << init_error
                 << " nonfinite=" << (bad_count != 0) << '\n';
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    int online_interval = 0;
    amrex::ParmParse("lbm3d").query("tgv_metrics_interval", online_interval);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        online_interval >= 0,
        "lbm3d.tgv_metrics_interval must be nonnegative.");
    lbm3d::Driver driver(tgv3d::MakeInitializer());
    lbm3d::LBM3D const& solver = driver.Solver();
    D3Q19Stencil const stencil = MakeD3Q19Stencil();
    int last_online_step = -1;
    if (online_interval > 0) {
      driver.Run([&](lbm3d::LBM3D const& current) {
        int const step = current.Step();
        if (step == 1 || step % online_interval == 0) {
          PrintOnlineTgvMetrics(current, stencil);
          last_online_step = step;
        }
      });
      if (solver.Step() != last_online_step) {
        PrintOnlineTgvMetrics(solver, stencil);
      }
    } else {
      driver.Run();
    }

    // Derive the requested 23 compact summaries without a resident macro field.
    auto const& f = solver.DistributionState();
    for (int comp = 0; comp < 4; ++comp) {
      PrintMacroSummary(f, comp, stencil, solver.IsAAFlipped());
    }
    for (int comp = 0; comp < f.nComp(); ++comp) {
      PrintFieldSummary(f, comp, 6 + comp, stencil,
                        solver.IsAAFlipped());
    }
    if (online_interval > 0) {
      amrex::Print() << "TGV_PRECISION real_bytes="
                     << sizeof(amrex::Real) << '\n';
    } else {
      PrintTgvMetrics(solver, stencil);
    }
  }
  amrex::Finalize();
}
