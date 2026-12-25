#ifndef LBM3D_TEST_PLATE_PROBE_H_
#define LBM3D_TEST_PLATE_PROBE_H_
#if LBM_ENABLE_TEST_HOOKS
#include <ReflectedLoadProbe.H>
#include "WallStateProbe.H"
#include <AMReX_Print.H>
#include <GridQuery.H>
#include <AMReX_ParReduce.H>

namespace lbm3d::test {
inline thread_local WallStateProbe* plate_state = nullptr;
inline thread_local bool inclined_probe = false;

// Two thin center sections of the single-rank inclined plate. Sample
// both cut and complete fluid cells before any signal from a tip arrives.
inline void InclinedColumn(LBM3D const& solver) {
  auto const& field = solver.DistributionState();
  auto const fields = field.const_arrays();
  auto const reader = solver.MakePhysicalPopulationReader();
  constexpr int count = 16 * 16 * 2;
  grid::CellLookup lookup(field.boxArray());
  std::vector<int> index(count);
  for (int a = 0; a < count; ++a) {
    int const box = lookup.Find(
        std::array<int, 3>{120 + a % 16, 120 + (a / 16) % 16, 127 + a / 256});
    AMREX_ALWAYS_ASSERT(box >= 0);
    index[a] = field.localindex(box);
    AMREX_ALWAYS_ASSERT(index[a] >= 0);
  }
  amrex::Gpu::DeviceVector<int> boxes(count);
  amrex::Gpu::copy(amrex::Gpu::hostToDevice, index.begin(), index.end(),
                   boxes.begin());
  amrex::Gpu::DeviceVector<double> values(count);
  auto const* map = boxes.data();
  auto* rho = values.data();
  amrex::ParallelFor(count, [=] AMREX_GPU_DEVICE(int a) noexcept {
    int const b = map[a];
    rho[a] = reader
                 .ReadMoments(fields[b], b, 120 + a % 16, 120 + (a / 16) % 16,
                              127 + a / 256)
                 .rho;
  });
  std::vector<double> host(count);
  amrex::Gpu::copy(amrex::Gpu::deviceToHost, values.begin(), values.end(),
                   host.begin());
  std::ofstream out;
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out.open("section." + std::to_string(solver.Step()));
  out << std::setprecision(17);
  for (int a = 0; a < count; ++a)
    out << 120 + a % 16 << ' ' << 120 + (a / 16) % 16 << ' ' << 127 + a / 256
        << ' ' << host[a] << '\n';
  out.close();
}

// Observe the stored, decoded state independently of the impulse reduction.
// At t=0..1 the central columns have no lateral or upper shear flux.
inline void PlateColumn(LBM3D const& solver) {
  auto const& f = solver.DistributionState();
  auto const fields = f.const_arrays();
  auto const reader = solver.MakePhysicalPopulationReader();
  using Sum = amrex::ReduceOpSum;
  for (int row = 131; row <= 132; ++row) {
    auto const data = amrex::ParReduce(
        amrex::TypeList<Sum, Sum, Sum, Sum, Sum>{},
        amrex::TypeList<double, double, double, double, double>{}, f,
        amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
            -> amrex::GpuTuple<double, double, double, double, double> {
          if (j != row || i < 126 || i >= 130 || k < 126 || k >= 130)
            return {0., 0., 0., 0., 0.};
          auto const m = reader.ReadMoments(fields[box], box, i, j, k);
          return {1., m.rho, m.rho * m.ux, m.rho * m.uy, m.rho * m.uz};
        });
    double sums[]{amrex::get<0>(data), amrex::get<1>(data), amrex::get<2>(data),
                  amrex::get<3>(data), amrex::get<4>(data)};
    amrex::ParallelDescriptor::ReduceRealSum(sums, 5);
    AMREX_ALWAYS_ASSERT(sums[0] == 16.);
    amrex::Print() << std::setprecision(17)
                   << "PLATE_COLUMN step=" << solver.Step() << " row=" << row
                   << " rho=" << sums[1] / 16. << " mx=" << sums[2] / 16.
                   << " my=" << sums[3] / 16. << " mz=" << sums[4] / 16.
                   << '\n';
  }
}

inline thread_local std::array<double, 3> returned{};
inline void PlateReturn(
    lbm3d::detail::BoundaryPlan<ibm::detail::WallReturn::Job> const& plan,
    amrex::Gpu::DeviceVector<double> const& masses) {
  std::vector<ibm::detail::WallReturn::Job> host(plan.size());
  std::vector<double> m(masses.size());
  if (!plan.empty()) {
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, plan.data(),
                     plan.data() + plan.size(), host.begin());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, masses.begin(), masses.end(),
                     m.begin());
  }
  returned = {};
  for (std::size_t i = 0; i < plan.size(); ++i) {
    auto const& c = host[i].cell;
    if (c[0] < 126 || c[0] >= 130 || c[2] < 126 || c[2] >= 130 || c[1] < 131 ||
        c[1] > 132)
      continue;
    double mass = 0;
    for (int q = 1; q < d3q19::ndir; ++q) {
      double const dm = m[18 * i + q - 1];
      mass += dm;
      returned[0] -= dm * d3q19::cx[q];
      returned[1] += dm * d3q19::cy[q];
      returned[2] -= dm * d3q19::cz[q];
    }
    AMREX_ALWAYS_ASSERT(std::abs(mass) < 1.e-17);
  }
}

// This fixture has a y-high horizontal wall cutting row 131. In the
// uniform interior, columns 126..129 receive mass from rows 131 and 132.
// The normal points down. The fluid-side x impulse is the body's drag.
inline void PlateImpulse(
    amrex::Geometry const& geometry,
    std::vector<ibm::ReflectedSourceKey> const& keys,
    amrex::Gpu::DeviceVector<ibm::ReflectedPopulationGpu::LoadMoments> const&
        moments) {
  AMREX_ALWAYS_ASSERT(keys.size() == moments.size());
  std::vector<ibm::ReflectedPopulationGpu::LoadMoments> host(keys.size());
  amrex::Gpu::copy(amrex::Gpu::deviceToHost, moments.begin(), moments.end(),
                   host.begin());
  double flux[3]{};
  for (std::size_t i = 0; i < keys.size(); ++i) {
    auto const& c = keys[i].cell;
    int const q = keys[i].incoming_direction;
    if (c[0] < 126 || c[0] >= 130 || c[2] < 126 || c[2] >= 130 || c[1] < 131 ||
        c[1] > 132 || d3q19::cy[q] != -1)
      continue;
    double const mass = 2 * host[i].reflected_mass;
    flux[0] += mass * d3q19::cx[q];
    flux[1] += mass;
    flux[2] += mass * d3q19::cz[q];
  }
  for (int d = 0; d < 3; ++d)
    flux[d] += returned[d];
  returned = {};
  amrex::ParallelDescriptor::ReduceRealSum(flux, 3);
  double const h = geometry.CellSize(0);
  for (auto& v : flux)
    v /= 16 * h * h * h;
  amrex::Print() << std::setprecision(17) << "PLATE_FLUX shear_x=" << flux[0]
                 << " normal=" << flux[1] << " shear_z=" << flux[2] << '\n';
}
} // namespace lbm3d::test
#endif
#endif
