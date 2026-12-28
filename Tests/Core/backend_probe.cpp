// Standalone CPU/CUDA experiment. Keep it out of the solver and its ABI.
#include <AAWorkPlan.H>
#include <CellOffset.H>
#include <Collision.H>
#include <Distribution.H>
#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Reduce.H>
#include <AMReX_ParallelDescriptor.H>
#ifdef AMREX_USE_CUDA
#include <DeviceTelemetry.H>
#endif

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <type_traits>
#include <vector>

namespace {
constexpr int width = lbm3d::detail::aa_group_size;
constexpr int nq = lbm3d::d3q19::ndir;
constexpr int patterns = 17;
static_assert(sizeof(lbm3d::Population) == sizeof(float));

// R6: the large box is virtual. Only selected coordinates are materialized.
template <class Offset> void CheckOffsets(int nx, int ny, int nz) {
  amrex::IntVect const low(-7, -31, -1);
  amrex::Box const box(low, low + amrex::IntVect(nx - 1, ny - 1, nz - 1));
  auto const lo = low.dim3();
  auto const n = Offset(box.numPts());
  amrex::GpuArray<Offset, 9> const offsets{
      0,          Offset(nx - 1), Offset(nx), width - 1, width,
      n / nz - 1, n / nz,         n - 2,      n - 1};
  int const count = offsets.size();
  amrex::Gpu::DeviceVector<amrex::Dim3> cells;
  cells.resize(count, amrex::GrowthStrategy::Exact);
  auto* out = cells.data();
  amrex::ParallelFor(count, [=] AMREX_GPU_DEVICE(int i) noexcept {
    out[i] = lbm3d::detail::CellFromOffset(offsets[i], lo, nx, ny);
  });
  std::vector<amrex::Dim3> host(count);
  amrex::Gpu::copy(amrex::Gpu::deviceToHost, cells.begin(), cells.end(),
                   host.begin());
  for (int i = 0; i < count; ++i) {
    auto const iv = box.atOffset(amrex::Long(offsets[i]));
    AMREX_ALWAYS_ASSERT(amrex::IntVect(host[i]) == iv);
  }
}

// E2: diagnostics on existing data only. Include two invalid locations
// straddling groups, without injecting failures into the collision itself.
void CheckReduction(double const* device, std::vector<double> const& host,
                    bool inject) {
  int const n = int(host.size());
  amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpMin, amrex::ReduceOpMax>
      op;
  amrex::ReduceData<int, int, double> data(op);
  op.eval(n, data,
          [=] AMREX_GPU_DEVICE(
              int i) noexcept -> amrex::GpuTuple<int, int, double> {
            bool const injected = inject && (i == width - 1 || i == n - 1);
            double const value = injected ? 2. : device[i];
            bool const bad = !(value > 0. && value < 1.);
            return {int(bad), bad ? i : n, bad ? 0. : value};
          });
  auto const v = data.value();
  auto const last = host.end() - int(inject);
  double const maximum =
      inject
          ? std::max(*std::max_element(host.begin(), host.begin() + width - 1),
                     *std::max_element(host.begin() + width, last))
          : *std::max_element(host.begin(), last);
  AMREX_ALWAYS_ASSERT(amrex::get<0>(v) == (inject ? 2 : 0));
  AMREX_ALWAYS_ASSERT(amrex::get<1>(v) == (inject ? width - 1 : n));
  AMREX_ALWAYS_ASSERT(amrex::get<2>(v) == maximum);
}

template <bool Forced> void Probe(int count) {
  int const padded = ((count + width - 1) / width) * width;
  auto const stencil = lbm3d::detail::MakePopulationStencil();
  amrex::GpuArray<double, 3> const impulse{0x1p-16, -0x1p-17, 0x1p-18};
  amrex::Gpu::DeviceVector<double> output;
  amrex::Gpu::DeviceVector<float> stored;
  output.resize(nq * padded, amrex::GrowthStrategy::Exact);
  stored.resize(nq * padded, amrex::GrowthStrategy::Exact);
  auto* raw = output.data();
  auto* encoded = stored.data();
#ifdef AMREX_USE_CUDA
  // A borrowed FAB can start at a later component of the same allocation.
  using lbm3d::input::BorrowedDeviceAddress;
  double stack_value = 0.;
  AMREX_ALWAYS_ASSERT(BorrowedDeviceAddress(raw));
  AMREX_ALWAYS_ASSERT(BorrowedDeviceAddress(raw + count));
  AMREX_ALWAYS_ASSERT(!BorrowedDeviceAddress(&stack_value));
#endif
  auto const collide = [=] AMREX_GPU_DEVICE(int i) noexcept {
    if (i >= count)
      return;
    int const p = i % patterns;
    double f[nq];
    for (int q = 0; q < nq; ++q) {
      float const deviation =
          p == 0 ? 0.f : ((q * 7 + p * 3) % 23 - 11) * 0x1p-16f;
      f[q] = lbm3d::DecodePopulation(deviation, stencil.weights[q]);
    }
    lbm3d::CellCollision<Forced> collision(
        f, stencil.cx.data(), stencil.cy.data(), stencil.cz.data(),
        lbm3d::MolecularRelaxation{0.75}, impulse, lbm3d::EquilibriumSponge{},
        0.);
    for (int q = 0; q < nq; ++q) {
      double const value = collision.PopulationAfterCollision(
          f[q], stencil.weights[q], stencil.cx[q], stencil.cy[q], stencil.cz[q],
          q);
      raw[q * count + i] = value;
      encoded[q * count + i] =
          lbm3d::EncodePopulation(value, stencil.weights[q]);
    }
  };
  auto launch = [&](bool fixed) {
    if (fixed)
      amrex::ParallelFor<width>(padded, collide);
    else
      amrex::ParallelFor(padded, collide);
  };

  std::vector<double> reference(nq * count);
  std::vector<float> bits(nq * count);
  for (bool fixed : {true, false}) {
    amrex::ParallelFor(nq * padded, [=] AMREX_GPU_DEVICE(int j) noexcept {
      raw[j] = -1.;
      encoded[j] = -1.f;
    });
    launch(fixed);
    std::vector<double> host(output.size());
    std::vector<float> copy(stored.size());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, output.begin(), output.end(),
                     host.begin());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, stored.begin(), stored.end(),
                     copy.begin());
    for (int j = 0; j < nq * padded; ++j) {
      if (j >= nq * count) {
        AMREX_ALWAYS_ASSERT(host[j] == -1. && copy[j] == -1.f);
        continue;
      }
      AMREX_ALWAYS_ASSERT(std::isfinite(host[j]) && host[j] > 0. &&
                          std::isfinite(copy[j]));
      if (fixed) {
        reference[j] = host[j];
        bits[j] = copy[j];
      }
      int const q = j / count;
      int const i = j % count;
      int const match = q * count + i % patterns;
      AMREX_ALWAYS_ASSERT(host[j] == reference[match] &&
                          std::bit_cast<std::uint32_t>(copy[j]) ==
                              std::bit_cast<std::uint32_t>(bits[match]));
      if (!fixed && i < patterns)
        std::cout << "VALUE " << Forced << ' ' << i << ' ' << q << ' '
                  << host[j] << ' ' << std::bit_cast<std::uint32_t>(copy[j])
                  << '\n';
    }
    host.resize(nq * count);
    CheckReduction(raw, host, false);
    CheckReduction(raw, host, true);
  }

  // E3: exclude setup, copies and validation. Alternate AB and BA.
  for (int r = 0; r < 4; ++r) {
    bool const fixed = r == 0 || r == 3;
    launch(fixed);
    amrex::Gpu::streamSynchronize();
    auto const start = std::chrono::steady_clock::now();
    constexpr int repetitions = 16;
    for (int i = 0; i < repetitions; ++i)
      launch(fixed);
    amrex::Gpu::streamSynchronize();
    auto const elapsed = std::chrono::steady_clock::now() - start;
    std::cout << "TIME " << Forced << ' ' << fixed << ' '
              << std::chrono::duration<double>(elapsed).count() / repetitions
              << '\n';
  }
}
} // namespace

int main(int argc, char** argv) {
  amrex::Initialize(argc, argv);
  AMREX_ALWAYS_ASSERT(amrex::ParallelDescriptor::NProcs() == 1);
  std::cout << std::setprecision(17);
  CheckOffsets<unsigned>(3, 43, 3);
  CheckOffsets<std::make_unsigned_t<amrex::Long>>(65537, 65539, 2);
  Probe<false>(512 * width + 1);
  Probe<true>(513 * width - 1);
#ifdef AMREX_USE_CUDA
  std::cout << "BACKEND CUDA\n";
#else
  std::cout << "BACKEND CPU\n";
#endif
  amrex::Finalize();
}
