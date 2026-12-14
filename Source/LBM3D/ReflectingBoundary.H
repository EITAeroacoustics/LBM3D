#ifndef LBM3D_REFLECTING_BOUNDARY_H_
#define LBM3D_REFLECTING_BOUNDARY_H_

#include <AMReX_Box.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_Periodicity.H>

#include <D3Q19.H>
#include <Distribution.H>
#include <BoundaryConditions.H>

#include <array>
#include <memory>
#include <vector>

namespace lbm3d {

namespace detail {
// One group covers consecutive cells of a disjoint boundary patch.
struct ReflectingGroup {
  amrex::BoxIndexer cells;
  amrex::Long first;
  int local_box;
  amrex::GpuArray<int, 6> specular_boxes;
};

} // namespace detail

// Stationary bounce-back and specular symmetry own reflecting-face links.
// A symmetry face exchanges only the four outgoing tangential diagonals.
class ReflectingBoundary {
public:
  ReflectingBoundary(DistributionFab& distribution, amrex::Box const& domain,
                     BoundaryConditions const& boundary);

  // Apply after HaloExchange::Finish. A step begun at an even index writes
  // reflecting ghosts; an odd index writes valid cells. Symmetry exchange
  // completes here; the caller synchronizes the final boundary writes.
  void Apply(bool old_step_even);

private:
  static constexpr int tangential_directions_per_face =
      d3q19::tangential_directions_per_face;

  struct SpecularFace {
    DistributionFab outgoing;
    std::vector<int> parent_boxes;
  };

  static constexpr int group_size = 128;

  DistributionFab& m_distribution;
  amrex::Gpu::DeviceVector<detail::ReflectingGroup> m_groups;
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
