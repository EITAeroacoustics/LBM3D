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

private:
  MappingOptions m_options;
  amrex::Vector<amrex::Long> m_rank_bytes;
};

} // namespace lbm3d

#endif
