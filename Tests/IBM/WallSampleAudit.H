#ifndef LBM3D_TESTS_WALL_SAMPLE_AUDIT_H_
#define LBM3D_TESTS_WALL_SAMPLE_AUDIT_H_
#include <ReflectedTransportCorrection.H>
#if LBM_ENABLE_TEST_HOOKS
#include "WallLiveAudit.H"
#endif
#include <Spalding.H>
#include <SurfelGpuSampler.H>
#include <AMReX_Print.H>
#include <iomanip>
#include <map>
#include <stdexcept>
#include <string>
namespace lbm3d::tests {
// Test-only observer. The serial reference uses a separate box-batched
// reader and CPU interpolation. Distributed runs report four sums per fine
// step for comparison to that reference, including both AA parities.
class WallSampleAudit final : public PopulationStepCorrection {
  ibm::ReflectedTransportCorrection& m_impl;
  std::vector<case_io::WallStencil> m_rows;
  std::map<case_io::CellIndex, int> m_index;
  std::unique_ptr<ibm::SurfelGpuSampler> m_reference;
  int m_step = 0;
#if LBM_ENABLE_TEST_HOOKS
  std::unique_ptr<WallLiveAudit> m_live;
#endif

public:
  WallSampleAudit(ibm::ReflectedTransportCorrection& impl,
                  std::vector<case_io::WallStencil> rows)
      : m_impl(impl), m_rows(std::move(rows)) {}
#if LBM_ENABLE_TEST_HOOKS
  void SetLive(std::unique_ptr<WallLiveAudit> live) {
    m_live = std::move(live);
  }
  bool Passed() const { return !m_live->study || m_live->study->passed; }
  void Enable(DistributionFab const& state, amrex::Geometry const& geometry,
              double dt, std::vector<SurfelBoxData> const& fluid) {
    m_live->Enable(m_impl, state, geometry, dt, fluid);
  }
  void Finish(int completed, DistributionFab const& state,
              PhysicalPopulationReader const& reader) {
    AMREX_ALWAYS_ASSERT(completed == m_step);
    m_live->Readback(completed, state, reader);
    m_live->Finish();
  }
#endif
  bool RequiresSpongeFreeLevel() const override { return true; }
  void Prepare(DistributionFab const& old,
               PhysicalPopulationReader const& physical, amrex::Real tau,
               bool even) override {
    AMREX_ALWAYS_ASSERT(even == (m_step % 2 == 0));
#if LBM_ENABLE_TEST_HOOKS
    m_live->Readback(m_step, old, physical);
    m_live->Begin(m_impl);
#endif
    try {
      m_impl.Prepare(old, physical, tau, even);
    } catch (std::runtime_error const& error) {
      amrex::Abort(std::string("Wall preparation failed: ") + error.what());
    }
#if LBM_ENABLE_TEST_HOOKS
    m_live->Check(m_step, m_impl);
#endif
    auto values = m_impl.LocalWallTarget();
    namespace mpi = amrex::ParallelDescriptor;
    mpi::ReduceRealSum(values.data(), 4);
    if (mpi::NProcs() == 1) {
      if (!m_reference) {
        std::vector<ibm::SurfelRequest> requests;
        auto include = [&](auto const& rows) {
          for (auto const& row : rows)
            for (auto const& e : row.support)
              if (m_index.emplace(e.cell, requests.size()).second)
                requests.push_back({e.cell});
        };
        include(m_rows);
#if LBM_ENABLE_TEST_HOOKS
        if (m_live->study)
          include(m_live->study->Reference());
#endif
        m_reference = std::make_unique<ibm::SurfelGpuSampler>(old, requests);
      }
      auto const& samples = m_reference->SampleMoments(physical);
      std::array<double, 4> expected{};
#if LBM_ENABLE_TEST_HOOKS
      auto const targets = m_live->Targets();
      AMREX_ALWAYS_ASSERT(targets.size() == m_rows.size());
      std::size_t facet = 0;
#endif
      for (auto const& row : m_rows) {
        case_io::Point3 u{};
        double rho = 0;
        for (auto const& e : row.support) {
          auto const& sample = samples[m_index.at(e.cell)];
          rho += e.weight * sample.rho;
          for (int d = 0; d < 3; ++d)
            u[d] += sample.velocity[d] * e.weight;
        }
        auto const& n = row.normal;
        double normal = u[0] * n[0] + u[1] * n[1] + u[2] * n[2];
        for (int d = 0; d < 3; ++d)
          u[d] -= normal * n[d];
        auto speed = std::hypot(u[0], u[1], u[2]);
        auto const wall =
            SpaldingLaw::Solve(speed, row.distance, (tau - .5) / 3, rho);
        AMREX_ALWAYS_ASSERT(wall.converged);
        expected[3] += wall.stress_magnitude;
#if LBM_ENABLE_TEST_HOOKS
        auto const& target = targets[facet++];
        if (m_live->study)
          m_live->study->Observe(facet - 1, row, u, rho, target.stress,
                                 (tau - .5) / 3,
                                 [&](auto const& cell) -> auto const& {
                                   return samples.at(m_index.at(cell));
                                 });
        AMREX_ALWAYS_ASSERT(std::abs(target.rho - rho) < 1.e-11 &&
                            std::abs(target.stress - wall.stress_magnitude) <
                                1.e-11);
#endif
        for (int d = 0; d < 3; ++d) {
          double const stress =
              speed > 0 ? -wall.stress_magnitude * (u[d] / speed) : 0.;
          expected[d] += row.area * stress;
#if LBM_ENABLE_TEST_HOOKS
          AMREX_ALWAYS_ASSERT(std::abs(target.impulse[d] / row.area - stress) <
                              1.e-11);
#endif
        }
      }
#if LBM_ENABLE_TEST_HOOKS
      if (m_live->study)
        m_live->study->Print(m_step);
#endif
      for (int d = 0; d < 4; ++d)
        AMREX_ALWAYS_ASSERT(std::abs(expected[d] - values[d]) <=
                            1.e-11 * (1 + std::abs(expected[d])));
    }
    amrex::Print() << std::setprecision(17)
                   << "WALL_SAMPLE old_step=" << m_step++
                   << " sums=" << values[0] << "," << values[1] << ","
                   << values[2] << "," << values[3] << "\n";
  }
  void Apply(DistributionFab& next, bool even) override {
    m_impl.Apply(next, even);
  }
};
} // namespace lbm3d::tests
#endif
