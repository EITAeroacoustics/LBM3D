#include <RelaxationPolicy.H>
#include <Collision.H>
#include <D3Q19.H>

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <cmath>
#include <iostream>

namespace {

// The Python reference prescribes the shear, so expected tau is independent
// of the GPU moment reduction and the quadratic root used by the solver.
struct Sample {
  amrex::Real tau0, cs, expected;
  amrex::GpuArray<amrex::Real, 3> impulse;
  amrex::GpuArray<amrex::Real, lbm3d::d3q19::ndir> values;
};

template <bool Forced, typename Relaxation>
void Check(Sample sample, Relaxation relaxation) {
  amrex::GpuArray<int, lbm3d::d3q19::ndir> cx{}, cy{}, cz{};
  for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
    cx[q] = lbm3d::d3q19::cx[q];
    cy[q] = lbm3d::d3q19::cy[q];
    cz[q] = lbm3d::d3q19::cz[q];
  }
  amrex::Gpu::DeviceScalar<amrex::Real> value;
  auto* result = value.dataPtr();
  amrex::ParallelFor(1, [=] AMREX_GPU_DEVICE(int) noexcept {
    auto moments = lbm3d::ComputeMoments(sample.values.data(), cx, cy, cz);
    if constexpr (Forced)
      moments = lbm3d::ApplyHalfForce(moments, sample.impulse);
    *result = relaxation.template EffectiveTau<Forced>(
        sample.values.data(), moments, cx.data(), cy.data(), cz.data(),
        sample.impulse);
  });
  amrex::Gpu::streamSynchronize();
  auto const actual = value.dataValue();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(actual - sample.expected) <= 1.e-12,
                                   "Smagorinsky manufactured shear mismatch.");
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  AMREX_ALWAYS_ASSERT(amrex::ParallelDescriptor::NProcs() == 1);
  int count = 0;
  std::cin >> count;
  AMREX_ALWAYS_ASSERT(count > 0);
  for (int index = 0; index < count; ++index) {
    Sample sample{};
    std::cin >> sample.tau0 >> sample.cs >> sample.expected;
    for (auto& component : sample.impulse)
      std::cin >> component;
    for (auto& population : sample.values)
      std::cin >> population;
    AMREX_ALWAYS_ASSERT(std::cin.good());
    lbm3d::RelaxationParameters parameters;
    parameters.cs = sample.cs;
    lbm3d::DispatchRelaxation(sample.tau0, parameters, [&](auto relaxation) {
      if (sample.impulse[0] != 0 || sample.impulse[1] != 0 ||
          sample.impulse[2] != 0)
        Check<true>(sample, relaxation);
      else
        Check<false>(sample, relaxation);
    });
  }
  amrex::Print() << "SMAGORINSKY samples=" << count << " passed\n";
  amrex::Finalize();
}
