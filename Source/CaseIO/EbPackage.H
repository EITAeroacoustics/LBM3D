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

// Optional CPU hint. Each unordered block pair counts distinct FP64 sends
// over one even/odd step pair. Root-only read. Missing means legacy V23,
// malformed or stale hints throw before any ownership is published.
struct EbRoutePair {
  int a, b;
  amrex::Long even, odd;
};
std::vector<EbRoutePair> ReadEbRoutes(std::string const& directory, int boxes);

// One FP64 value per distinct remote rank. ids includes the donor and all
// requesting boxes. Root-only optional hint with the same errors as EbRoutes.
struct EbSampleGroup {
  std::vector<int> ids;
  amrex::Long even, odd;
};
std::vector<EbSampleGroup> ReadEbSamples(std::string const& directory,
                                         int level, int boxes);

std::vector<case_io::EbBlock>
ReadEbBlocks(std::string const& directory, LoadedCasePackage const& package,
             amrex::DistributionMapping const& mapping);
} // namespace lbm3d
#endif
