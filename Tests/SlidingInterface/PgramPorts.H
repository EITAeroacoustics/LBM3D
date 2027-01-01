#ifndef LBM3D_TESTS_PGRAM_PORTS_H_
#define LBM3D_TESTS_PGRAM_PORTS_H_
#include "PgramFlow.H"
#include <AMReX_Gpu.H>
#include <iostream>
#include <limits>

namespace lbm3d::sliding::pgram {
// Same stator cell centres for half-link and V25 spheres and for tones.
// Only the first six values of the shared axial scratch are used here.
using PortBuffer = amrex::Gpu::DeviceScalar<amrex::GpuArray<double, 12>>;
inline void pressurePorts(Flow const& flow, int t, PortBuffer& sample,
                          double scale = 1.) {
  auto const grid = flow.grid;
  auto const* state = flow.old.data();
  auto const* index = flow.lookup.data();
  auto* out = sample.dataPtr();
  amrex::ParallelFor(6, [=] AMREX_GPU_DEVICE(int a) noexcept {
    int const sign = a % 2 ? -1 : 1,
              d = sign * int((a < 4 ? 32.5 : 21.5) * scale) - (sign < 0);
    int const id =
        grid.cell(a >= 4 ? d : 0, a < 2 ? d : 0, a >= 2 && a < 4 ? d : 0);
    (*out)[a] = index[id] < 0 ? std::numeric_limits<double>::quiet_NaN()
                              : state[index[id]].r / 3.;
  });
  auto data = sample.dataValue();
  std::cout << "PG_PORTS " << t;
  for (int i = 0; i < 6; ++i) {
    AMREX_ALWAYS_ASSERT(std::isfinite(data[i]));
    std::cout << ' ' << data[i];
  }
  std::cout << '\n';
}
} // namespace lbm3d::sliding::pgram
#endif
