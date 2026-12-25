#ifndef LBM3D_TEST_WALL_STATE_PROBE_H_
#define LBM3D_TEST_WALL_STATE_PROBE_H_

#include <CurvedWall.H>
#include <LBM3D.H>
#include <PhysicalPopulations.H>
#include <WallLaw.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>
#include <fstream>
#include <iomanip>
#include <map>
#include <string>

namespace lbm3d::test {

// Test-only snapshots. Keep geometric area vectors independent of the normal
// used for the wall closure. An outer sample must never add a second area.
class WallStateProbe {
public:
  using Job = ibm::detail::CurvedWall::Job;
  struct Sample {
    Moments m;
    double yplus, viscosity_ratio, subgrid_ratio;
    double target_yplus, target_ratio, target_shear_x;
  };

  WallStateProbe(std::string prefix, int interval, std::vector<Job> const& jobs,
                 std::vector<case_io::EbBlock> const& blocks,
                 ibm::detail::WallVelocityPlan* sampling)
      : output(std::move(prefix)), stride(interval), sites(jobs),
        outer(sampling) {
    AMREX_ALWAYS_ASSERT(stride > 0);
    for (auto const& block : blocks)
      for (auto const& p : block.boundaries)
        area.emplace(p.cell,
                     std::array<double, 2>{p.area * p.normal[0], p.area});
  }

  template <class Relaxation, class Fields>
  void Launch(PhysicalPopulationReader reader, Relaxation model, Fields fields,
              double nu, double const* sampled, Sample* result) {
    plan.Submit([=] AMREX_GPU_DEVICE(Job const& job, int index) noexcept {
      auto const& c = job.cell;
      auto const& n = job.normal;
      auto const m =
          reader.ReadMoments(fields[job.grid], job.grid, c[0], c[1], c[2]);
      double const un = m.ux * n[0] + m.uy * n[1] + m.uz * n[2];
      double const tx = m.ux - un * n[0], ty = m.uy - un * n[1],
                   tz = m.uz - un * n[2];
      double const speed = std::sqrt(tx * tx + ty * ty + tz * tz);
      auto const law = SpaldingLaw::Solve(speed, job.distance, nu, m.rho);
      double const yp =
          law.converged ? job.distance * law.friction_speed / nu : -1.;
      double incoming[d3q19::ndir];
      reader.ReadCell(fields[job.grid], c[0], c[1], c[2], incoming);
      constexpr auto cx = d3q19::cx, cy = d3q19::cy, cz = d3q19::cz;
      auto const les_tau = model.template EffectiveTau<false>(
          incoming, m, cx.data(), cy.data(), cz.data(), {});
      auto& value = result[index];
      value = {m,
               yp,
               speed > 0 ? yp * law.friction_speed / speed : 1.,
               (les_tau - 0.5) / (3 * nu),
               0.,
               0.,
               0.};
      if (sampled) {
        auto const* u = sampled + 3 * job.donor;
        double const un2 = u[0] * n[0] + u[1] * n[1] + u[2] * n[2];
        double const x = u[0] - un2 * n[0], y = u[1] - un2 * n[1],
                     z = u[2] - un2 * n[2];
        double const s = std::sqrt(x * x + y * y + z * z);
        auto const target =
            SpaldingLaw::Solve(s, job.sample_distance, nu, m.rho);
        value.target_yplus =
            target.converged ? job.sample_distance * target.friction_speed / nu
                             : -1.;
        value.target_ratio =
            s > 0 ? value.target_yplus * target.friction_speed / s : 1.;
        value.target_shear_x = s > 0 ? target.stress_magnitude * x / s : 0.;
      }
    });
  }

  void SampleStep(LBM3D const& solver, int step) {
    if (step % stride != 0)
      return;
    // Export-only ranks must join the sparse observation exchange too.
    auto const reader = solver.MakePhysicalPopulationReader();
    auto const* sampled = outer ? outer->Gather(reader) : nullptr;
    if (sites.empty())
      return;
    auto const& field = solver.DistributionState();
    if (plan.empty()) {
      for (auto& site : sites) {
        site.grid = field.localindex(site.grid);
        AMREX_ALWAYS_ASSERT(site.grid >= 0);
      }
      plan.Upload(sites);
      values.resize(sites.size());
      host.resize(sites.size());
    }
    auto const fields = field.const_arrays();
    auto const nu = (solver.RelaxationTime() - 0.5) / 3.;
    auto* result = values.data();
    reader.WithRelaxation(solver.RelaxationTime(), [&](auto model) {
      Launch(reader, model, fields, nu, sampled, result);
    });
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, values.begin(), values.end(),
                     host.begin());
    std::ofstream stream;
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    stream.open(output + "." + std::to_string(step) + "." +
                std::to_string(amrex::ParallelDescriptor::MyProc()));
    stream << std::setprecision(17);
    std::ofstream targets;
    if (outer) {
      targets.exceptions(std::ios::badbit | std::ios::failbit);
      targets.open(output + ".targets." + std::to_string(step) + "." +
                   std::to_string(amrex::ParallelDescriptor::MyProc()));
      targets << std::setprecision(17);
    }
    for (std::size_t i = 0; i < sites.size(); ++i) {
      auto const& job = sites[i];
      auto const& v = host[i];
      AMREX_ALWAYS_ASSERT(v.yplus >= 0 && std::isfinite(v.viscosity_ratio));
      auto const a = area.find(job.cell);
      if (outer) {
        AMREX_ALWAYS_ASSERT(a != area.end() && v.target_yplus >= 0 &&
                            std::isfinite(v.target_ratio) &&
                            std::isfinite(v.target_shear_x));
        targets << job.cell[0] << ' ' << job.cell[1] << ' ' << job.cell[2]
                << ' ' << job.sample_distance << ' ' << v.target_yplus << ' '
                << v.target_ratio << ' ' << v.target_shear_x << ' '
                << a->second[1] << '\n';
      }
      stream << job.cell[0] << ' ' << job.cell[1] << ' ' << job.cell[2] << ' '
             << job.distance << ' ' << (a == area.end() ? 0 : a->second[0])
             << ' ' << v.m.rho << ' ' << v.m.ux << ' ' << v.m.uy << ' '
             << v.m.uz << ' ' << v.yplus << ' ' << v.viscosity_ratio << ' '
             << v.subgrid_ratio << ' ' << (a != area.end()) << '\n';
    }
    stream.close();
    if (outer)
      targets.close();
  }

private:
  std::string output;
  int stride;
  std::vector<Job> sites;
  ibm::detail::WallVelocityPlan* outer;
  std::map<case_io::CellIndex, std::array<double, 2>> area;
  lbm3d::detail::BoundaryPlan<Job> plan;
  amrex::Gpu::DeviceVector<Sample> values;
  std::vector<Sample> host;
};
} // namespace lbm3d::test
#endif
