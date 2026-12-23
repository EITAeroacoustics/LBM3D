#ifndef LBM3D_REFLECTING_BOUNDARY_H_
#define LBM3D_REFLECTING_BOUNDARY_H_

#include "BoundaryPlan.H"
#include <AMReX_GpuContainers.H>
#include <AMReX_Geometry.H>
#include <AMReX_Periodicity.H>

#include <D3Q19.H>
#include <Distribution.H>
#include <BoundaryConditions.H>

#include <array>
#include <memory>

namespace lbm3d {

namespace detail {
struct SurfacePatch {
  int face, local;
};
using ReflectingGroup = BoundaryGroup<amrex::GpuArray<int, 6>>;
using SurfaceGroup = BoundaryGroup<SurfacePatch>;
} // namespace detail

// Stationary bounce-back and specular symmetry own reflecting-face links.
// A symmetry face exchanges only the four outgoing tangential diagonals.
class ReflectingBoundary {
public:
  ReflectingBoundary(DistributionFab& distribution,
                     amrex::Geometry const& geometry,
                     BoundaryConditions const& boundary);

  // Apply after HaloExchange::Finish. A step begun at an even index writes
  // reflecting ghosts; an odd index writes valid cells. Symmetry exchange
  // completes here; the caller synchronizes the final boundary writes.
  void Apply(bool old_step_even);
  std::size_t DeviceBytes() const {
    auto bytes = m_groups.DeviceBytes() + m_pack.DeviceBytes();
    for (auto const& face : m_specular_faces)
      if (face)
        bytes += LocalFabBytes(face->outgoing);
    return bytes;
  }

private:
  static constexpr int tangential_directions_per_face =
      d3q19::tangential_directions_per_face;

  struct SpecularFace {
    DistributionFab outgoing;
    int exchange_components = 2;
  };

  DistributionFab& m_distribution;
  detail::BoundaryPlan<detail::ReflectingGroup> m_groups;
  detail::BoundaryPlan<detail::SurfaceGroup> m_pack;
  std::array<std::unique_ptr<SpecularFace>, 6> m_specular_faces;
  amrex::Periodicity m_periodicity;
  amrex::GpuArray<int, 3> m_domain_lo{};
  amrex::GpuArray<int, 3> m_domain_hi{};
  amrex::GpuArray<BoundaryCondition, 6> m_face_conditions{};
  amrex::GpuArray<int, d3q19::ndir> m_cx{};
  amrex::GpuArray<int, d3q19::ndir> m_cy{};
  amrex::GpuArray<int, d3q19::ndir> m_cz{};
  amrex::GpuArray<int, d3q19::ndir> m_opposite{};
  amrex::GpuArray<int, 3 * d3q19::ndir> m_specular_directions{};
  amrex::GpuArray<int, 6 * tangential_directions_per_face>
      m_face_tangential_directions{};
  amrex::GpuArray<int, 6> m_face_normal_direction{};
};

} // namespace lbm3d

#endif
