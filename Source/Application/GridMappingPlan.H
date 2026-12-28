#ifndef LBM3D_APPLICATION_GRID_MAPPING_PLAN_H_
#define LBM3D_APPLICATION_GRID_MAPPING_PLAN_H_

#include <AMReX_Box.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Vector.H>

#include "SurfacePlan.H"
#include <array>
#include <cstddef>
#include <string>

namespace lbm3d {

struct LoadedCasePackage;

struct PartitionOptions {
  std::string mode = "weighted_sfc";
  amrex::Vector<double> weights{1., 1., 1., 1.};
  int population_budget_mib = 0;
  bool report_details = false;
  bool estimate_storage = false;
  bool report_resources = false;
};

// Parse once for all levels, including configuration-only runs.
PartitionOptions ReadPartitionOptions();

// Request one AMReX partition per level in package order. Accumulate
// storage estimates across the AA fields that coexist on each rank.
class GridMappingPlan {
public:
  explicit GridMappingPlan(PartitionOptions const& options)
      : m_options(options) {}

  amrex::DistributionMapping SelectLevel(std::string const& directory,
                                         LoadedCasePackage const& package,
                                         int level);

  std::string StorageSummary(bool restarting) const;

  // AA includes each FAB's ghosts. Fresh starts use only valid macro cells.
  static std::size_t PopulationBytes(amrex::Box const& box);
  static std::size_t InitialMacroBytes(amrex::Long valid_cells);

private:
  PartitionOptions m_options;
  SurfaceHints m_hints;
  amrex::DistributionMapping m_parent;
  amrex::Vector<amrex::Long> m_rank_bytes;
  // First failing owner and level. Only the I/O rank accumulates estimates.
  std::array<int, 2> m_limit_failure{-1, -1};
  // Only present on the I/O rank with resource logging enabled.
  amrex::Vector<long double> m_rank_updates;
  std::size_t m_peak_macro_bytes = 0;
  int m_peak_macro_rank = 0;
  int m_peak_macro_level = 0;
};

} // namespace lbm3d

#endif
