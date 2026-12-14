#ifndef LBM3D_APPLICATION_CASE_MAPPING_H_
#define LBM3D_APPLICATION_CASE_MAPPING_H_

#include <AMReX_DistributionMapping.H>
#include <AMReX_Vector.H>

#include <string>

namespace lbm3d {

struct LoadedCasePackage;

struct MappingOptions {
  std::string mode = "automatic";
  amrex::Vector<double> weights{1., 1., 1., 1.};
  int population_budget_mib = 0;
  bool report_details = false;
  bool estimate_storage = false;
  bool report_resources = false;
};

// Parse once for all levels, including configuration-only runs.
MappingOptions ReadMappingOptions();

// One pass over a package, in level order. All AA levels coexist on device.
class CaseMapper {
public:
  explicit CaseMapper(MappingOptions const& options) : m_options(options) {}

  amrex::DistributionMapping SelectLevel(std::string const& directory,
                                         LoadedCasePackage const& package,
                                         int level);

  std::string StorageSummary(bool restarting) const;

private:
  MappingOptions m_options;
  amrex::Vector<amrex::Long> m_rank_bytes;
  // Only present on the I/O rank with resource logging enabled.
  amrex::Vector<long double> m_rank_updates;
  amrex::Long m_peak_macro_bytes = 0;
  int m_peak_macro_rank = 0;
  int m_peak_macro_level = 0;
};

} // namespace lbm3d

#endif
