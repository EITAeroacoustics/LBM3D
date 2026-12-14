#ifndef LBM3D_EB_PACKAGE_H_
#define LBM3D_EB_PACKAGE_H_
#include <CasePackage.H>
#include <EbTransportData.H>
#include <AMReX_DistributionMapping.H>
#include <functional>

namespace lbm3d {

struct EbBlockWork {
  amrex::Long sources;
  amrex::Long arrivals;
};

// Local, streaming read. The I/O rank consumes each finest-level box once
// in ID order. A malformed record aborts the read and invalidates prior rows.
void ReadEbWork(std::string const& directory, LoadedCasePackage const& package,
                std::function<void(int, EbBlockWork)> const& consume);

std::vector<case_io::EbBlock>
ReadEbBlocks(std::string const& directory, LoadedCasePackage const& package,
             amrex::DistributionMapping const& mapping);
} // namespace lbm3d
#endif
