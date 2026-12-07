#ifndef LBM3D_DRIVER_H_
#define LBM3D_DRIVER_H_

#include "LBM3D.H"
#include "SolverParameters.H"

#include <AMReX_BoxArray.H>

#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace lbm3d {

class CoarseFineBoundary;

namespace detail {

class RunControl {
public:
  explicit RunControl(SolverParameters const& parameters);

  void Start();
  bool ShouldAdvance(LBM3D const& solver) const;
  // Report progress and return true when the wall clock limit is reached.
  bool FinishStep(LBM3D const& solver) const;

private:
  // A wall limit is approximate; polling every four completed steps avoids
  // a collective on every step and can overshoot by at most three steps.
  static constexpr int wall_check_interval = 4;
  int m_max_step;
  amrex::Real m_stop_time;
  amrex::Real m_wall_time_limit_s;
  int m_progress_interval;
  amrex::Real m_wall_start = 0.0;
};

} // namespace detail

// Owns one solver run: initialization, stopping rules, and step progress.
class Driver {
public:
  Driver(SolverParameters parameters, CaseDefinition case_definition,
         amrex::Geometry const& geometry, amrex::AmrInfo const& mesh_info,
         std::optional<GridLayout> grid_layout = std::nullopt);

  // Run collectively once on all MPI ranks. after_step runs on every rank;
  // callbacks must enter MPI collectives in the same order on every rank.
  // The optional correction must remain alive until Run returns.
  void Run(std::function<void(LBM3D const&)> const& after_step = {},
           PopulationStepCorrection* correction = nullptr);
  LBM3D const& Solver() const { return m_solver; }

private:
  LBM3D m_solver;
  detail::RunControl m_control;
};

// Owns a fixed hierarchy. Each child performs two steps per parent step.
class FixedHierarchyDriver {
public:
  // Child coverage is derived from each finer level's boxes at ratio 2:1.
  FixedHierarchyDriver(SolverParameters parameters,
                       std::vector<CaseDefinition> definitions,
                       std::vector<amrex::Geometry> geometries,
                       amrex::AmrInfo const& mesh_info,
                       std::vector<GridLayout> layouts);
  ~FixedHierarchyDriver();

  // Run collectively once. after_init runs after every level and interface
  // is initialized, before the first coarse step. after_step runs after both
  // child steps and restriction. Both callbacks run on every rank and must
  // enter MPI collectives in the same order. The optional finest_correction
  // must remain alive until Run returns.
  void
  Run(std::function<void(FixedHierarchyDriver const&)> const& after_step = {},
      PopulationStepCorrection* finest_correction = nullptr,
      std::function<void(FixedHierarchyDriver const&)> const& after_init = {});
  int LevelCount() const { return static_cast<int>(m_levels.size()); }
  LBM3D const& Level(int level) const { return *m_levels.at(level); }
  std::vector<amrex::BoxArray> const& CoveredRegions() const {
    return m_covered_regions;
  }

private:
  void AdvanceLevel(int level, PopulationStepCorrection* finest_correction);

  std::vector<std::unique_ptr<LBM3D>> m_levels;
  std::vector<std::unique_ptr<CoarseFineBoundary>> m_interfaces;
  std::vector<amrex::BoxArray> m_covered_regions;
  detail::RunControl m_control;
  int m_max_safe_coarse_step = 0;
};

} // namespace lbm3d

#endif
