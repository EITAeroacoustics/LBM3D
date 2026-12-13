#ifndef LBM3D_EB_PACKAGE_WRITER_H_
#define LBM3D_EB_PACKAGE_WRITER_H_
#include <EbPackage.H>
namespace lbm3d {
void WriteEbBlocks(std::string const& directory, int level, int subdivisions,
                   amrex::Geometry const& geometry,
                   amrex::BoxArray const& boxes,
                   amrex::DistributionMapping const& mapping,
                   std::vector<case_io::EbBlock> const& plans);
}
#endif
