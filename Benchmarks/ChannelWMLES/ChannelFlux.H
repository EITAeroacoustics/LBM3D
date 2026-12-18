#ifndef LBM3D_CHANNEL_FLUX_H_
#define LBM3D_CHANNEL_FLUX_H_

#include <LBM3D.H>
#include <PhysicalPopulations.H>
#include <Spalding.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <algorithm>
#include <iomanip>

namespace channel {
// Short-window audit only. Each plane has two tangential momentum budgets.
// Keep populations with positive and negative cy separate so the reducer
// can assemble interior fluxes from the NEXT completed state's arrivals.
class FluxAudit {
  using Real = amrex::Real;
  static constexpr int columns = 11;
  int m_height;
  amrex::Vector<Real> m_host;
  amrex::Gpu::DeviceVector<Real> m_device;

public:
  explicit FluxAudit(int height)
      : m_height(height), m_host(2 * columns * height),
        m_device(m_host.size()) {}

  template <typename Relaxation>
  void Collect(lbm3d::LBM3D const& solver, int layer, Real nu, Real drive,
               Relaxation relaxation) {
    using namespace amrex;
    auto const& field = solver.DistributionState();
    auto const arrays = field.const_arrays();
    auto const reader = solver.MakePhysicalPopulationReader();
    Real const distance = (layer - 0.5) * solver.TimeStep();
    GpuArray<Real, 3> const impulse{drive * solver.TimeStep(), 0., 0.};
    int const ny = m_height;
    auto* data = m_device.data();
    ParallelFor(
        field, [=] AMREX_GPU_DEVICE(int local, int i, int j, int k) noexcept {
          constexpr auto cx = lbm3d::d3q19::cx;
          constexpr auto cy = lbm3d::d3q19::cy;
          constexpr auto cz = lbm3d::d3q19::cz;
          constexpr auto weights = lbm3d::d3q19::weight_numerators;
          constexpr int count = lbm3d::d3q19::ndir;
          Real f[count], post[count];
          reader.ReadCell(arrays[local], i, j, k, f);
          reader.ReadPostCollisionCell<true>(arrays[local], local, i, j, k,
                                             relaxation, post);
          auto const m = reader.MomentsFrom(f, local, i, j, k);
          Real const effective = relaxation.template EffectiveTau<true>(
              f, m, cx.data(), cy.data(), cz.data(), impulse);
          Real scale = 0;
          if (j == layer - 1 || j == ny - layer) {
            Real const speed = std::sqrt(m.ux * m.ux + m.uz * m.uz);
            auto const request =
                lbm3d::SpaldingLaw::Solve(speed, distance, nu, m.rho);
            AMREX_ALWAYS_ASSERT(request.converged);
            if (speed > 0)
              scale = request.stress_magnitude / speed;
          }
          for (int d = 0; d < 2; ++d) {
            Real values[columns]{};
            for (int q = 1; q < count; ++q) {
              int const tangent = d == 0 ? cx[q] : cz[q];
              if (!tangent)
                continue;
              Real const weight =
                  Real(weights[q]) / lbm3d::d3q19::weight_denominator;
              Real const encoded = lbm3d::DecodePopulation(
                  lbm3d::EncodePopulation(post[q], weight), weight);
              values[0] += tangent * f[q];
              values[1] += tangent * encoded;
              values[10] += tangent * (encoded - post[q]);
              if (cy[q]) {
                int const offset = cy[q] > 0 ? 2 : 3;
                values[offset] += tangent * f[q];
                values[offset + 2] += tangent * encoded;
                values[6] += tangent * cy[q] * (encoded - post[q]);
              }
            }
            // Raw incoming momentum has no Guo half impulse. The corrected
            // velocity is used only for convection, shear and wall requests.
            Real const velocity = d == 0 ? m.ux : m.uz;
            values[7] = m.rho * velocity * m.uy;
            Real const xy =
                values[2] - values[3] - values[7] + 0.5 * m.uy * impulse[2 * d];
            values[8] = -xy * (effective - 0.5) / effective;
            values[9] = scale * velocity;
            for (int c = 0; c < columns; ++c)
              Gpu::Atomic::Add(data + (2 * j + d) * columns + c, values[c]);
          }
        });
  }

  void Observe(lbm3d::LBM3D const& solver, int layer, Real nu, Real drive) {
    using namespace amrex;
    auto const& geom = solver.DomainGeometry();
    int const ny = m_height;
    std::fill(m_host.begin(), m_host.end(), 0.);
    Gpu::copy(Gpu::hostToDevice, m_host.begin(), m_host.end(),
              m_device.begin());
    Real const tau = lbm3d::LBM3D::CheckedRelaxationTime(nu, geom);
    solver.MakePhysicalPopulationReader().WithRelaxation(
        tau, [&](auto relaxation) {
          Collect(solver, layer, nu, drive, relaxation);
        });
    Gpu::copy(Gpu::deviceToHost, m_device.begin(), m_device.end(),
              m_host.begin());
    ParallelDescriptor::ReduceRealSum(m_host.data(), int(m_host.size()),
                                      ParallelDescriptor::IOProcessorNumber());
    if (!ParallelDescriptor::IOProcessor())
      return;
    Real const area = Real(geom.Domain().length(0)) * geom.Domain().length(2);
    for (int j = 0; j < ny; ++j) {
      Print line;
      line << std::setprecision(17) << "FLUX " << solver.Step() << " " << j;
      for (int c = 0; c < 2 * columns; ++c)
        line << " " << m_host[2 * columns * j + c] / area;
      line << "\n";
    }
  }
};
} // namespace channel
#endif
