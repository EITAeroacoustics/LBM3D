#ifndef LBM3D_IBM_SURFEL_CORRECTION_H_
#define LBM3D_IBM_SURFEL_CORRECTION_H_

#include <PopulationStepCorrection.H>
#include <SurfelPackage.H>

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>

#include <array>
#include <memory>
#include <vector>

namespace lbm3d::ibm {

// Fixed no-slip Surfel correction for one active level. Geometry and MPI
// ownership are planned once; Prepare gathers sparse old-state values and Apply
// writes one physical value per affected AA slot. Bounce masses are always
// computed; force and torque accumulation is optional.
class SurfelCorrection final : public PopulationStepCorrection {
public:
  SurfelCorrection(std::vector<SurfelBoxData> local_boxes,
                   amrex::BoxArray const& boxes,
                   amrex::DistributionMapping const& mapping,
                   amrex::Geometry const& geometry, bool collect_loads = true);
  ~SurfelCorrection() override;

  void Prepare(DistributionFab const& old_state,
               PhysicalPopulationReader const& physical, amrex::Real tau,
               bool old_step_even) override;
  void Apply(DistributionFab& next_state, bool old_step_even) override;

  // Full cells are implicit; only sparse cut/solid cells need density samples.
  double MissingFluidMass(DistributionFab const& state,
                          PhysicalPopulationReader const& physical,
                          amrex::Real tau);
  double FluidVolume() const;
  double MissingFluidVolume() const;
  // The torque origin is the area-weighted centroid of the static Surfels.
  std::array<double, 3> MomentCenter() const;
  std::array<double, 3> LocalBodyImpulse() const;
  std::array<double, 3> LocalBodyTorqueImpulse() const;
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
