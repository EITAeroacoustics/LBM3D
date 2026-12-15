#ifndef LBM3D_IBM_REFLECTED_TRANSPORT_CORRECTION_H_
#define LBM3D_IBM_REFLECTED_TRANSPORT_CORRECTION_H_

#include <PopulationStepCorrection.H>
#include <EbTransportData.H>
#include <BodyRegion.H>

#include <array>
#include <memory>
#include <vector>

namespace amrex {
class BoxArray;
class DistributionMapping;
class Geometry;
} // namespace amrex

namespace lbm3d {
struct SurfelBoxData;
}

namespace lbm3d::ibm {

#if LBM_ENABLE_TEST_HOOKS
// Times count successful AA steps, not the number of contributing ranks.
struct WallLimitTotals {
  amrex::Long steps = 0, groups = 0, limited = 0, first_limited = 0;
  double requested = 0., withheld = 0., minimum = 1.;
};
#endif

// Fixed EB2 reflected transport on the finest level. All
// geometry and rank routing is planned once; each fine step only samples the
// old physical state, transports masses, and replaces affected AA slots.
// EB2 records are read during construction and are not retained.
class ReflectedTransportCorrection final : public PopulationStepCorrection {
public:
  ReflectedTransportCorrection(
      std::vector<case_io::EbBlock> local_transport_boxes,
      std::vector<SurfelBoxData> const& local_surfel_boxes,
      amrex::BoxArray const& boxes, amrex::DistributionMapping const& mapping,
      amrex::Geometry const& geometry, bool collect_loads,
      int feedback_subdivisions = 0);
  ~ReflectedTransportCorrection() override;

  // Build distribution-dependent routes collectively after the finest level
  // is initialized and before its first AA step.
  void Initialize(DistributionFab const& distribution);

  bool RequiresSpongeFreeLevel() const override { return true; }
  bool AllowsOddCollisionSplit() const override;
  void Prepare(DistributionFab const& old_state,
               PhysicalPopulationReader const& physical, amrex::Real tau,
               bool old_step_even) override;
  void Apply(DistributionFab& next_state, bool old_step_even) override;

  std::array<double, 3> MomentCenter() const;
  std::array<double, 3> AccumulatedLocalBodyImpulse() const;
  std::array<double, 3> AccumulatedLocalBodyTorqueImpulse() const;
  bool HasWallSampling() const;
  std::array<double, 4> LocalWallTarget() const;
  // Owned groups, limited groups, requested and withheld impulse norms.
  std::array<double, 4> LocalWallLimits() const;
#if LBM_ENABLE_TEST_HOOKS
  void BeginWallWindow(int fine_step);
  std::array<WallLimitTotals, 2> TakeWallWindow();
#endif
  void PlanBodyLoads(std::vector<BodyRegion> const& bodies);
  std::vector<double> const& LocalBodyLoads() const;
  void SetCollectLoads(bool collect_loads);
  void ResetAccumulatedLoad();

private:
  friend struct WallStepView;
  struct Impl;
  std::unique_ptr<Impl> m_impl;
};

} // namespace lbm3d::ibm

#endif
