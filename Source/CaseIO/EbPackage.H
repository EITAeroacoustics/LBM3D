#ifndef LBM3D_EB_PACKAGE_H_
#define LBM3D_EB_PACKAGE_H_
#include <CasePackage.H>
#include <EbTransportData.H>
#include <AMReX_DistributionMapping.H>

namespace lbm3d {
std::vector<case_io::EbBlock>
ReadEbBlocks(std::string const& directory, LoadedCasePackage const& package,
             amrex::DistributionMapping const& mapping);
}
#endif
