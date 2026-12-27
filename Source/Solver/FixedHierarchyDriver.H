#ifndef LBM3D_FIXED_HIERARCHY_DRIVER_H_
#define LBM3D_FIXED_HIERARCHY_DRIVER_H_

#include <ArrayCapacity.H>
#include <CaseDefinition.H>
#include <GridLayout.H>
#include "SolverParameters.H"
#include <PhysicsParameters.H>

#include <AMReX_BoxArray.H>
#include <AMReX_Geometry.H>

#include <functional>
#include <memory>
#include <vector>

namespace lbm3d {

class CoarseFineInterface;
class LBM3D;
class PopulationStepCorrection;
namespace detail {
class RunControl;
struct ShellLayout;
} // namespace detail

// Owns a fixed hierarchy with a complete level 0 domain. Each child performs
// two steps per parent step and may cover only part of its parent.
class FixedHierarchyDriver {
public:
  // Child coverage is derived from each finer level's boxes at ratio 2:1.
  // The driver sets GridLayout::covers_domain for every level.
  FixedHierarchyDriver(SolverParameters parameters, PhysicsParameters physics,
                       std::vector<CaseDefinition> definitions,
                       std::vector<amrex::Geometry> geometries,
                       std::vector<GridLayout> layouts);
  ~FixedHierarchyDriver();

  // Run collectively once. after_init runs after every level and interface
  // is initialized, before the first coarse step. after_step runs after both
  // child steps and restriction. Enable each callback on all ranks or none.
  // Complete matching MPI operations before returning or throwing. A callback
  // exception ends Run on every rank. The optional finest_correction must
  // remain alive until Run returns.
  char const*
  Run(std::function<void(FixedHierarchyDriver const&)> const& after_step = {},
      PopulationStepCorrection* finest_correction = nullptr,
      std::function<void(FixedHierarchyDriver const&)> const& after_init = {});
  // Local payload after interface initialization, indexed by parent level.
  struct InterfaceStorage {
    std::size_t fields, exchange_per_space, odd_links, odd_bytes;
  };
  // exchange_per_space retains the combined pinned send and receive sizes.
  InterfaceStorage InterfaceBytes(int parent) const;
  std::size_t InterfaceDeviceBytes(int parent) const;
  ArrayCapacity InterfaceCapacity(int parent) const;
  // Exchange tiles and restriction indices only. Excludes fields, odd
  // links and the staging buffers already reported above.
  std::size_t InterfacePlanDeviceBytes(int parent) const;
  int LevelCount() const { return static_cast<int>(m_levels.size()); }
  LBM3D const& Level(int level) const { return *m_levels.at(level); }
  std::vector<amrex::BoxArray> const& CoveredRegions() const {
    return m_covered_regions;
  }

private:
  friend class detail::RunControl;
  void AdvanceLevel(int level, PopulationStepCorrection* finest_correction);

  std::vector<std::unique_ptr<LBM3D>> m_levels;
  std::vector<std::unique_ptr<CoarseFineInterface>> m_interfaces;
  std::vector<amrex::BoxArray> m_covered_regions;
  // Validation results live only until the interface plans are built.
  std::vector<detail::ShellLayout> m_shell_layouts;
  std::unique_ptr<detail::RunControl> m_control;
};

} // namespace lbm3d

#endif
