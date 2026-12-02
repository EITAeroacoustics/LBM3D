#include <cstdint>
#include <cstring>
#include <cmath>
#include <iomanip>
#include <limits>

#include <AMReX.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <LBM3D.H>

#include "StateSummary.H"

namespace lbm3d {
namespace {

AMREX_GPU_DEVICE AMREX_FORCE_INLINE amrex::Real
MomentComponent(lbm3d::Moments const& moments, int component) noexcept {
  if (component == 0) {
    return moments.rho;
  }
  if (component == 1) {
    return moments.ux;
  }
  if (component == 2) {
    return moments.uy;
  }
  return moments.uz;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE std::uint64_t
value_bits(amrex::Real value) noexcept {
  const double number = static_cast<double>(value);
#if defined(__CUDA_ARCH__)
  return static_cast<std::uint64_t>(__double_as_longlong(number));
#else
  std::uint64_t bits;
  std::memcpy(&bits, &number, sizeof(bits));
  return bits;
#endif
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE std::uint64_t
field_hash(amrex::Real value, int i, int j, int k, int comp) noexcept {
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
                       int output_comp,
                       lbm3d::PhysicalPopulationReader physical) {
  auto const arrays = field.const_arrays();
  auto const values = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum,
                      amrex::ReduceOpMin, amrex::ReduceOpMax>{},
      amrex::TypeList<amrex::Real, amrex::Real, amrex::Real, amrex::Real>{},
      field, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
          -> amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Real,
                             amrex::Real> {
        amrex::Real const value =
            physical.Read(arrays[box], i, j, k, source_comp);
        return {value, value * value, value, value};
      });
  amrex::Real sum = amrex::get<0>(values);
  amrex::Real squares = amrex::get<1>(values);
  amrex::Real minimum = amrex::get<2>(values);
  amrex::Real maximum = amrex::get<3>(values);
  MPI_Comm const comm = amrex::ParallelContext::CommunicatorSub();
  auto const real_type =
      amrex::ParallelDescriptor::Mpi_typemap<amrex::Real>::type();
  BL_MPI_REQUIRE(
      MPI_Allreduce(MPI_IN_PLACE, &sum, 1, real_type, MPI_SUM, comm));
  BL_MPI_REQUIRE(
      MPI_Allreduce(MPI_IN_PLACE, &squares, 1, real_type, MPI_SUM, comm));
  BL_MPI_REQUIRE(
      MPI_Allreduce(MPI_IN_PLACE, &minimum, 1, real_type, MPI_MIN, comm));
  BL_MPI_REQUIRE(
      MPI_Allreduce(MPI_IN_PLACE, &maximum, 1, real_type, MPI_MAX, comm));
  // Use the summary component number in the coordinate-sensitive hash.
  auto const fingerprint = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum>{},
      amrex::TypeList<unsigned long long, unsigned long long>{}, field,
      amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
          -> amrex::GpuTuple<unsigned long long, unsigned long long> {
        amrex::Real const value =
            physical.Read(arrays[box], i, j, k, source_comp);
        const auto hash = field_hash(value, i, j, k, output_comp);
        return {hash & 0xffffffffULL, hash >> 32};
      });
  unsigned long long hashes[2] = {amrex::get<0>(fingerprint),
                                  amrex::get<1>(fingerprint)};
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, hashes, 2, MPI_UNSIGNED_LONG_LONG,
                               MPI_SUM,
                               amrex::ParallelContext::CommunicatorSub()));
  amrex::Print() << std::setprecision(17)
                 << "FIELD_SUMMARY lev=0 comp=" << output_comp << " sum=" << sum
                 << " norm2=" << std::sqrt(squares) << " min=" << minimum
                 << " max=" << maximum << " hash0=" << hashes[0]
                 << " hash1=" << hashes[1] << '\n';
}

void PrintMacroSummary(lbm3d::DistributionFab const& f, int component,
                       lbm3d::PhysicalPopulationReader physical) {
  auto const arrays = f.const_arrays();
  auto const values = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum,
                      amrex::ReduceOpMin, amrex::ReduceOpMax>{},
      amrex::TypeList<amrex::Real, amrex::Real, amrex::Real, amrex::Real>{}, f,
      amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
          -> amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Real,
                             amrex::Real> {
        auto const moments = physical.ReadMoments(arrays[box], i, j, k);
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
  BL_MPI_REQUIRE(
      MPI_Allreduce(MPI_IN_PLACE, &sum, 1, real_type, MPI_SUM, comm));
  BL_MPI_REQUIRE(
      MPI_Allreduce(MPI_IN_PLACE, &squares, 1, real_type, MPI_SUM, comm));
  BL_MPI_REQUIRE(
      MPI_Allreduce(MPI_IN_PLACE, &minimum, 1, real_type, MPI_MIN, comm));
  BL_MPI_REQUIRE(
      MPI_Allreduce(MPI_IN_PLACE, &maximum, 1, real_type, MPI_MAX, comm));
  auto const fingerprint = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum>{},
      amrex::TypeList<unsigned long long, unsigned long long>{}, f,
      amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
          -> amrex::GpuTuple<unsigned long long, unsigned long long> {
        auto const moments = physical.ReadMoments(arrays[box], i, j, k);
        auto const hash =
            field_hash(MomentComponent(moments, component), i, j, k, component);
        return {hash & 0xffffffffULL, hash >> 32};
      });
  unsigned long long hashes[2] = {amrex::get<0>(fingerprint),
                                  amrex::get<1>(fingerprint)};
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, hashes, 2, MPI_UNSIGNED_LONG_LONG,
                               MPI_SUM, comm));
  amrex::Print() << std::setprecision(17)
                 << "FIELD_SUMMARY lev=0 comp=" << component << " sum=" << sum
                 << " norm2=" << std::sqrt(squares) << " min=" << minimum
                 << " max=" << maximum << " hash0=" << hashes[0]
                 << " hash1=" << hashes[1] << '\n';
}

} // namespace

void PrintStateSummary(lbm3d::LBM3D const& solver) {
  // Derive the requested 23 compact summaries without a resident macro field.
  auto const& f = solver.DistributionState();
  auto const physical = solver.MakePhysicalPopulationReader();
  for (int comp = 0; comp < 4; ++comp) {
    PrintMacroSummary(f, comp, physical);
  }
  for (int comp = 0; comp < f.nComp(); ++comp) {
    PrintFieldSummary(f, comp, 6 + comp, physical);
  }
}

} // namespace lbm3d
