#ifndef LBM3D_TEST_RING_IMPULSE_PROBE_H_
#define LBM3D_TEST_RING_IMPULSE_PROBE_H_
#if LBM_ENABLE_TEST_HOOKS
#include <ReflectedLoadProbe.H>
#include <WallLaw.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <array>
#include <cmath>
#include <iomanip>

namespace lbm3d::test {
// Axial impulse of a sphere with onset flow along +x. Pair both members
// of a reflected path on its arrival owner. Only the sum over patches is
// independent of allocating an oblique hit to arrival or departure.
class RingImpulseProbe {
public:
  using Wall = ibm::detail::WallReturn;
  using Plan = lbm3d::detail::BoundaryPlan<Wall::Job>;
  enum Metric {
    Area,
    Raw,
    Rest,
    Isotropic,
    IsotropicNormal,
    Surface,
    ExcessNormal,
    Shear,
    Target,
    FullArea,
    FullError,
    ReversedArea,
    ReturnNormal,
    Normal,
    Static,
    Count
  };
  static constexpr int bins = 18;
  struct Row {
    double value[Count];
    int ring;
  };

private:
  amrex::Gpu::DeviceVector<Row> rows;
  int stride = 0, samples = 0;
  double impulse = 0., viscosity = 0.;
  inline static thread_local RingImpulseProbe* current = nullptr;

public:
  static void Observe(Plan const& jobs, Wall::Arrival const* links,
                      ibm::RoutedMassView arrival, double const* mass,
                      ibm::PostCollisionCellValues const* patch,
                      double const* velocity,
                      ibm::detail::PressureStress const* law_stress) {
    auto& self = *current;
    bool const first = self.samples++ == 0;
    if (jobs.empty())
      return;
    AMREX_ALWAYS_ASSERT(links && arrival.size);
    double const nu = self.viscosity;
    if (self.rows.empty())
      self.rows.resize(jobs.size());
    AMREX_ALWAYS_ASSERT(self.rows.size() == jobs.size());
    auto* out = self.rows.data();
    jobs.Submit([=] AMREX_GPU_DEVICE(Wall::Job const& j, int i) noexcept {
      auto& row = out[i];
      if (first) {
        auto const& r = j.radius;
        // Use the EB2 centroid, not the normal of an individual facet.
        double const theta =
            std::atan2(std::sqrt(r[1] * r[1] + r[2] * r[2]), -r[0]);
        int const k = int(theta * (18. / 3.14159265358979323846));
        row.ring = k >= bins ? bins - 1 : k;
        for (double& v : row.value)
          v = 0.;
      }
      constexpr auto x = d3q19::cx, y = d3q19::cy, z = d3q19::cz;
      double f[3]{}, emitted[3]{};
      for (int a = j.begin_arrival; a < j.end_arrival; ++a) {
        auto const link = links[a];
        int const q = link.direction;
        double const m = 2. * arrival[link.route];
        f[0] += x[q] * m;
        f[1] += y[q] * m;
        f[2] += z[q] * m;
      }
      double rho = patch[j.density].populations[0];
      for (int q = 1; q < d3q19::ndir; ++q) {
        rho += patch[j.density].populations[q];
        double const dm = mass[18 * i + q - 1];
        emitted[0] += x[q] * dm;
        emitted[1] += y[q] * dm;
        emitted[2] += z[q] * dm;
      }
      auto const& n = j.normal;
      auto const* u = velocity + 3 * j.donor;
      double pn = 0, dn = 0, un = 0, en = 0;
      for (int d = 0; d < 3; ++d) {
        f[d] -= emitted[d];
        pn += j.pressure[d] * n[d];
        dn += (f[d] - rho * j.pressure[d]) * n[d];
        un += u[d] * n[d];
        en += emitted[d] * n[d];
      }
      double square = 0;
      for (int d = 0; d < 3; ++d) {
        double const t = u[d] - un * n[d];
        square += t * t;
      }
      // Full activation in shape0 does not allocate a closure table.
      // Reread the same local inputs without changing the emitted impulse.
      double const utau =
          SpaldingLaw::Solve(std::sqrt(square), j.distance, nu, rho)
              .friction_speed;
      double const target =
          square > 0
              ? (law_stress ? j.area_dt * law_stress[j.patch_slot].magnitude
                            : j.area_dt * rho * utau * utau) *
                    (u[0] - un * n[0]) / std::sqrt(square)
              : 0.;
      double const shear = f[0] - rho * j.pressure[0] - dn * n[0];
      auto& v = row.value;
      v[Area] += j.area_dt;
      v[Raw] += f[0];
      v[Rest] += j.pressure[0];
      v[Isotropic] += (rho - 1.) * j.pressure[0];
      v[IsotropicNormal] += (rho - 1.) * pn * n[0];
      v[Surface] += (rho - 1.) * j.area_dt * n[0] / 3.;
      v[ExcessNormal] += dn * n[0];
      v[Shear] += shear;
      v[Target] += target;
      {
        v[FullArea] += j.area_dt;
        v[FullError] += std::abs(shear - target);
      }
      if (target < 0.)
        v[ReversedArea] += j.area_dt;
      v[ReturnNormal] += std::abs(en);
      v[Normal] += (rho - 1.) * pn + dn;
      v[Static] += (rho - 1.) * j.area_dt / 3.;
    });
  }

  void Start(int interval, double nu) {
    viscosity = nu;
    AMREX_ALWAYS_ASSERT(!current && interval > 0);
    stride = interval;
    current = this;
    arrival_probe = Observe;
  }
  ~RingImpulseProbe() {
    if (current == this) {
      arrival_probe = nullptr;
      current = nullptr;
    }
  }
  void FinishStep(int step, double force, double dt) {
    if (!stride)
      return;
    impulse += force * dt;
    if (step % stride != 0)
      return;
    AMREX_ALWAYS_ASSERT(samples == 8 * stride);
    // One local record per boundary job, only at the end of a window.
    // A fixed traversal avoids atomics and no full field is copied.
    std::vector<Row> local(rows.size());
    if (!rows.empty())
      amrex::Gpu::copy(amrex::Gpu::deviceToHost, rows.begin(), rows.end(),
                       local.begin());
    std::array<double, bins * Count> sums{};
    for (auto const& row : local) {
      AMREX_ALWAYS_ASSERT(row.ring >= 0 && row.ring < bins);
      for (int j = 0; j < Count; ++j)
        sums[row.ring * Count + j] += row.value[j];
    }
    amrex::ParallelDescriptor::ReduceRealSum(sums.data(), int(sums.size()));
    double check = 0.;
    for (int k = 0; k < bins; ++k) {
      auto const* v = sums.data() + k * Count;
      check += v[Raw];
      std::ostringstream line;
      line << std::setprecision(17) << "RING_IMPULSE step=" << step
           << " bin=" << k << " data=";
      for (int j = 0; j < Count; ++j) {
        AMREX_ALWAYS_ASSERT(std::isfinite(v[j]));
        line << (j ? "," : "") << v[j];
      }
      amrex::Print() << line.str() << '\n';
    }
    amrex::Print() << std::setprecision(17) << "RING_CHECK step=" << step
                   << " dt=" << dt * stride << " impulse=" << impulse
                   << " delta=" << (check - impulse) << '\n';
    AMREX_ALWAYS_ASSERT(std::abs(check - impulse) < 1.e-10 * dt * stride);
    samples = 0;
    impulse = 0.;
  }
};
} // namespace lbm3d::test
#endif
#endif
