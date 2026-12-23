#include "RunDiagnostics.H"
#include <LBM3D.H>
#include <PhysicalPopulations.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <algorithm>
#include <type_traits>
#include <Smagorinsky.H>
#include <iomanip>
#include <limits>
#include <sstream>

namespace lbm3d {
namespace {

// Single-level Spalding channels have periodic tangents, a uniform force
// density and no sponge. Report raw plane moments so temporal covariance
// can be formed after selecting a stationary window.
class PlanarProfile final : public StepObserver {
  static constexpr int columns = 17;
  int m_interval, m_last = -1;
  std::array<double, 3> m_force;
  amrex::Gpu::DeviceVector<double> m_device;
  amrex::Vector<double> m_host;

public:
  PlanarProfile(int interval, std::array<double, 3> force)
      : m_interval(interval), m_force(force) {}

  void Initialize(Levels const& levels) override {
    AMREX_ALWAYS_ASSERT(levels.size() == 1);
    auto const& solver = *levels.front();
    int const ny = solver.DomainGeometry().Domain().length(1);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        ny <= std::numeric_limits<int>::max() / columns,
        "Planar profile exceeds the MPI reduction count.");
    m_host.resize(ny * columns);
    m_device.resize(m_host.size());
    Record(solver);
  }

  void AfterStep(Levels const& levels) override {
    auto const& solver = *levels.front();
    if (solver.Step() % m_interval == 0)
      Record(solver);
  }

  void BeforeCheckpoint(Levels const& levels) override {
    Record(*levels.front());
  }
  void Finish(Levels const& levels) override { Record(*levels.front()); }

  template <class Relaxation>
  void Collect(LBM3D const& solver, PhysicalPopulationReader reader,
               Relaxation relaxation) {
    using namespace amrex;
    auto const& field = solver.DistributionState();
    int const low = solver.DomainGeometry().Domain().smallEnd(1);
    Real const tau = solver.RelaxationTime();
    Real const dt = solver.TimeStep();
    GpuArray<Real, 3> const impulse{dt * m_force[0], dt * m_force[1],
                                    dt * m_force[2]};
    auto* data = m_device.data();
    // One thread per x,y column in the local valid box. Sum over z before
    // touching the shared plane bins, keeping adjacent x reads coalesced.
    for (MFIter mfi(field); mfi.isValid(); ++mfi) {
      auto const input = field.const_array(mfi);
      int const local = mfi.LocalIndex();
      Box slice = mfi.validbox();
      int const last = slice.bigEnd(2);
      slice.setRange(2, slice.smallEnd(2));
      ParallelFor(
          slice, [=] AMREX_GPU_DEVICE(int i, int j, int first) noexcept {
            constexpr auto cx = d3q19::cx;
            constexpr auto cy = d3q19::cy;
            constexpr auto cz = d3q19::cz;
            Real sums[columns]{};
            for (int k = first; k <= last; ++k) {
              Real f[d3q19::ndir];
              reader.ReadCell(input, i, j, k, f);
              auto const m = reader.MomentsFrom(f, local, i, j, k);
              auto const [rho, u, v, w] = m;
              auto const& model = relaxation;
              auto const& force = impulse;
              Real xy = 0., zy = 0., effective;
              if constexpr (std::is_same_v<std::decay_t<decltype(relaxation)>,
                                           SmagorinskyRelaxation>) {
                Real raw[2];
                effective = model.template EffectiveTau<true>(
                    f, m, cx.data(), cy.data(), cz.data(), force, raw);
                xy = raw[0];
                zy = raw[1];
              } else {
                effective = model.template EffectiveTau<true>(
                    f, m, cx.data(), cy.data(), cz.data(), force);
                for (int q = 1; q < d3q19::ndir; ++q) {
                  xy += f[q] * (cx[q] * cy[q]);
                  zy += f[q] * (cz[q] * cy[q]);
                }
              }
              xy -= rho * u * v;
              zy -= rho * w * v;
              xy += 0.5 * (u * impulse[1] + v * impulse[0]);
              zy += 0.5 * (w * impulse[1] + v * impulse[2]);
              Real const mol = -(tau - .5) / effective,
                         sgs = -(effective - tau) / effective;
              Real const values[columns] = {
                  rho,      rho * u,  rho * w,  u,        v,        w,
                  u * u,    v * v,    w * w,    u * v,    u * w,    v * w,
                  xy * mol, xy * sgs, zy * mol, zy * sgs, effective};
              for (int c = 0; c < columns; ++c)
                sums[c] += values[c];
            }
            for (int c = 0; c < columns; ++c)
              Gpu::Atomic::Add(data + columns * (j - low) + c, sums[c]);
          });
    }
  }

private:
  void Record(LBM3D const& solver) {
    if (m_last == solver.Step())
      return;
    using namespace amrex;
    std::fill(m_host.begin(), m_host.end(), 0.);
    Gpu::copy(Gpu::hostToDevice, m_host.begin(), m_host.end(),
              m_device.begin());
    auto const reader = solver.MakePhysicalPopulationReader();
    reader.WithRelaxation(solver.RelaxationTime(), [&](auto relaxation) {
      Collect(solver, reader, relaxation);
    });
    Gpu::copy(Gpu::deviceToHost, m_device.begin(), m_device.end(),
              m_host.begin());
    namespace pd = ParallelDescriptor;
    pd::ReduceRealSum(m_host.data(), int(m_host.size()),
                      pd::IOProcessorNumber());
    m_last = solver.Step();
    if (!pd::IOProcessor())
      return;
    auto const& domain = solver.DomainGeometry().Domain();
    double const area = double(domain.length(0)) * domain.length(2);
    constexpr char const* names[columns] = {
        "rho",    "rho_u",  "rho_w",        "u",  "v",  "w",      "uu",
        "vv",     "ww",     "uv",           "uw", "vw", "mol_xy", "sgs_xy",
        "mol_zy", "sgs_zy", "tau_effective"};
    std::ostringstream lines;
    lines << std::setprecision(17);
    for (int j = 0; j < domain.length(1); ++j) {
      lines << "PLANAR_PROFILE step=" << m_last << " j=" << j;
      for (int c = 0; c < columns; ++c)
        lines << " " << names[c] << "=" << m_host[columns * j + c] / area;
      lines << "\n";
    }
    Print() << lines.str();
  }
};
} // namespace

std::unique_ptr<StepObserver> MakePlanarProfile(int interval,
                                                std::array<double, 3> force) {
  return std::make_unique<PlanarProfile>(interval, force);
}
} // namespace lbm3d
