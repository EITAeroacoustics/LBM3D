#ifndef LBM3D_IBM_REFLECTED_TRANSPORT_CORRECTION_H_
#define LBM3D_IBM_REFLECTED_TRANSPORT_CORRECTION_H_

#include <PopulationStepCorrection.H>
#include <ReflectedTransportData.H>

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

// Fixed convex-Surfel reflected transport on the finest level. All
// geometry and rank routing is planned once; each fine step only samples the
// old physical state, transports masses, and replaces affected AA slots.
// Surfel records are read during construction and are not retained.
class ReflectedTransportCorrection final : public PopulationStepCorrection {
public:
  ReflectedTransportCorrection(
      std::vector<case_io::ReflectedTransportBoxData> local_transport_boxes,
      std::vector<SurfelBoxData> const& local_surfel_boxes,
      amrex::BoxArray const& boxes, amrex::DistributionMapping const& mapping,
      amrex::Geometry const& geometry, bool collect_loads);
  ~ReflectedTransportCorrection() override;

  // Build distribution-dependent routes collectively after the finest level
  // is initialized and before its first AA step.
  void Initialize(DistributionFab const& distribution);

  bool RequiresSpongeFreeLevel() const override { return true; }
  void Prepare(DistributionFab const& old_state,
               PhysicalPopulationReader const& physical, amrex::Real tau,
               bool old_step_even) override;
  void Apply(DistributionFab& next_state, bool old_step_even) override;

  std::array<double, 3> MomentCenter() const;
  std::array<double, 3> AccumulatedLocalBodyImpulse() const;
  std::array<double, 3> AccumulatedLocalBodyTorqueImpulse() const;
  void SetCollectLoads(bool collect_loads);
  void ResetAccumulatedLoad();

private:
  struct Impl;
  std::unique_ptr<Impl> m_impl;
};

} // namespace lbm3d::ibm

#endif
