#ifndef LBM3D_OPEN_BOUNDARY_H_
#define LBM3D_OPEN_BOUNDARY_H_

#include <AMReX_Box.H>
#include <AMReX_GpuContainers.H>

#include <D3Q19.H>
#include <Distribution.H>
#include <BoundaryConditions.H>

#include <array>
#include <memory>
#include <vector>

namespace lbm3d {

class PhysicalPopulationReader;
struct OpenMassTotals;
struct EquilibriumSponge;
namespace detail {
struct AAWorkPlan;
}
namespace detail {
struct OpenFaceState {
  amrex::Real density;
  amrex::GpuArray<amrex::Real, 3> velocity;
};
} // namespace detail

// Inlets and outlets extrapolate from the adjacent cell along one axis.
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
  void SampleSponge(PhysicalPopulationReader reader,
                    amrex::MultiFab const& strength,
                    EquilibriumSponge const& sponge, double tau);
  // Enqueue after HaloExchange::Finish; the caller synchronizes after all
  // boundary modules. old_step_even is the pre-advance step parity.
  void Apply(bool old_step_even, PhysicalPopulationReader post_step_reader);

private:
  struct LocalPlan {
    int local_box;
    std::array<amrex::Box, 6> face_interiors;
    std::vector<amrex::Box> intersections;
  };

  std::unique_ptr<MassWindow> m_mass;
  DistributionFab& m_distribution;
  std::vector<LocalPlan> m_local_plans;
  amrex::GpuArray<int, 3> m_domain_lo{};
  amrex::GpuArray<int, 3> m_domain_hi{};
  amrex::GpuArray<BoundaryCondition, 6> m_face_conditions{};
  amrex::GpuArray<detail::OpenFaceState, 6> m_reference{};
  amrex::GpuArray<amrex::Real, d3q19::ndir> m_weights{};
  amrex::GpuArray<int, d3q19::ndir> m_cx{};
  amrex::GpuArray<int, d3q19::ndir> m_cy{};
  amrex::GpuArray<int, d3q19::ndir> m_cz{};
  amrex::GpuArray<int, d3q19::ndir> m_opposite{};
};

} // namespace lbm3d

#endif
