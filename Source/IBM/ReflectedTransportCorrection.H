#ifndef LBM3D_IBM_REFLECTED_TRANSPORT_CORRECTION_H_
#define LBM3D_IBM_REFLECTED_TRANSPORT_CORRECTION_H_

#include <PopulationStepCorrection.H>
#include <EbTransportData.H>
#include <BodyRegion.H>
#include "WallObservation.H"

#include <array>
#include <cstddef>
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
namespace detail {
class CurvedWall;
}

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
      amrex::Geometry const& geometry, bool collect_loads);
  // Configured wall constructor. Every rank provides a plan, even if empty.
  ReflectedTransportCorrection(
      std::vector<case_io::EbBlock> local_transport_boxes,
      std::vector<SurfelBoxData> const& local_surfel_boxes,
      amrex::BoxArray const& boxes, amrex::DistributionMapping const& mapping,
      amrex::Geometry const& geometry, bool collect_loads,
      std::unique_ptr<detail::CurvedWall> wall);
  ~ReflectedTransportCorrection() override;

  // Build distribution-dependent routes collectively after the finest level
  // is initialized and before its first AA step.
  void Initialize(DistributionFab const& distribution);

  // After Initialize, local live vector payload in bytes. Host excludes
  // pinned storage. No borrowed fields, shared AMReX layouts, spare capacity,
  // transient construction data or allocator overhead. No synchronization.
  struct LocalStorage {
    std::size_t host, device, pinned;
  };
  LocalStorage StorageBytes() const;
  LocalStorage StorageCapacity() const;
  // Temporary host mirrors during upload only, excluded from retained bytes.
  std::size_t UploadHostBytes() const;

  bool RequiresSpongeFreeLevel() const override { return true; }
  bool AllowsOddCollisionSplit() const override;
  // Peers may already be waiting for data when Prepare fails. Exceptions
  // abort the MPI job on multiple ranks and propagate unchanged on one rank.
  void Prepare(DistributionFab const& old_state,
               PhysicalPopulationReader const& physical, amrex::Real tau,
               bool old_step_even) override;
  void Apply(DistributionFab& next_state, bool old_step_even) override;

  std::array<double, 3> MomentCenter() const;
  std::array<double, 3> AccumulatedLocalBodyImpulse() const;
  std::array<double, 3> AccumulatedLocalBodyTorqueImpulse() const;
  void PlanBodyLoads(std::vector<BodyRegion> const& bodies);
  std::vector<double> const& LocalBodyLoads() const;
  void SetCollectLoads(bool collect_loads);
  void ResetAccumulatedLoad();
  void ObserveWallIn(int fine_steps);
  // Both reads are collective, including ranks without local wall jobs.
  // The first returns local contributions. The second routes them to patch
  // owners before the caller merges contributions in source order.
  std::vector<WallObservation> WallObservations() const;
  std::vector<WallObservation> OwnedWallObservations();

private:
  LocalStorage MeasureStorage(bool retained) const;
  struct Impl;
  std::unique_ptr<Impl> m_impl;
};

} // namespace lbm3d::ibm

#endif
