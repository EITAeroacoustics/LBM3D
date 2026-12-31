#ifndef LBM3D_OPEN_BOUNDARY_H_
#define LBM3D_OPEN_BOUNDARY_H_

#include "BoundaryPlan.H"
#include <AMReX_GpuContainers.H>

#include <D3Q19.H>
#include <Distribution.H>
#include <BoundaryConditions.H>

#include <memory>

namespace lbm3d {

class PhysicalPopulationReader;
struct OpenMassTotals;
struct EquilibriumSponge;
namespace detail {
struct AAWorkPlan;
struct OpenFaceState {
  amrex::Real density;
  amrex::GpuArray<amrex::Real, 3> velocity;
};
} // namespace detail

// Velocity planes use local stress regularization. Density planes use
// in-plane moments and an adjacent-cell correction at fixed density.
// No-slip junctions extrapolate only missing, unreflected links.
// At far-field intersections fill only missing links after reflection;
// a reflected link stays with ReflectingBoundary when its source exists.
class OpenBoundary {
public:
  OpenBoundary(DistributionFab& distribution, amrex::Box const& domain,
               BoundaryConditions const& boundary);
  ~OpenBoundary();
  // CUDA extended lambdas require public enclosing methods and group types.
  struct MassWindow;
  void SampleMass(PhysicalPopulationReader reader, bool before);

  void BeginMass(detail::AAWorkPlan const& plan);
  OpenMassTotals TakeMass(double cell_volume);
  bool TracksMass() const { return bool(m_mass); }
  std::size_t DeviceBytes() const;
  void SampleSponge(PhysicalPopulationReader reader,
                    amrex::MultiFab const& strength,
                    EquilibriumSponge const& sponge, double tau);
  // Enqueue after HaloExchange::Finish; the caller synchronizes after all
  // boundary modules. old_step_even is the pre-advance step parity.
  void Apply(bool old_step_even, PhysicalPopulationReader post_step_reader);

private:
  std::unique_ptr<MassWindow> m_mass;
  DistributionFab& m_distribution;
  // A negative face denotes a disjoint edge or corner.
  detail::BoundaryPlan<detail::BoundaryGroup<int>> m_faces;
  amrex::GpuArray<int, 3> m_domain_lo{};
  amrex::GpuArray<int, 3> m_domain_hi{};
  amrex::GpuArray<BoundaryCondition, 6> m_face_conditions{};
  amrex::GpuArray<detail::OpenFaceState, 6> m_reference{};
  amrex::Gpu::DeviceVector<amrex::Real> m_far_values;
};

} // namespace lbm3d

#endif
