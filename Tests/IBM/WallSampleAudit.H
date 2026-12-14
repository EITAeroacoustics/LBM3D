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
#endif
  bool RequiresSpongeFreeLevel() const override { return true; }
  void Prepare(DistributionFab const& old,
               PhysicalPopulationReader const& physical, amrex::Real tau,
               bool even) override {
    AMREX_ALWAYS_ASSERT(even == (m_step % 2 == 0));
#if LBM_ENABLE_TEST_HOOKS
    if (m_step == 0)
      m_live->Enable(m_impl);
#endif
    try {
      m_impl.Prepare(old, physical, tau, even);
    } catch (std::runtime_error const& error) {
      amrex::Abort(std::string("Wall preparation failed: ") + error.what());
    }
#if LBM_ENABLE_TEST_HOOKS
    m_live->Check(m_step);
#endif
    auto values = m_impl.LocalWallTarget();
    namespace mpi = amrex::ParallelDescriptor;
    mpi::ReduceRealSum(values.data(), 4);
    if (mpi::NProcs() == 1) {
      if (!m_reference) {
        std::vector<ibm::SurfelRequest> requests;
        for (auto const& row : m_rows)
          for (auto const& e : row.support)
            if (m_index.emplace(e.cell, requests.size()).second)
              requests.push_back({e.cell});
        m_reference = std::make_unique<ibm::SurfelGpuSampler>(old, requests);
      }
      auto const& samples = m_reference->SampleMoments(physical);
      std::array<double, 4> expected{};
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
        if (speed > 0)
          for (int d = 0; d < 3; ++d)
            expected[d] -= row.area * wall.stress_magnitude * (u[d] / speed);
      }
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
