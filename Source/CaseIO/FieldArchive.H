#ifndef LBM3D_FIELD_ARCHIVE_H_
#define LBM3D_FIELD_ARCHIVE_H_

#include <string>

namespace amrex {
class BoxArray;
class MultiFab;
class DistributionMapping;
} // namespace amrex

namespace lbm3d {
struct SpongeLayout;
struct SpongeDefinition;
} // namespace lbm3d

namespace lbm3d::case_io::detail {
void WritePackageSponge(std::string const& directory,
                        SpongeLayout const& layout,
                        amrex::DistributionMapping const& base_mapping,
                        SpongeDefinition const& definition, bool vismf);

// VisMF owns the data and file layout. CaseIO binds the raw FP64 values
// to the global box order, independent of the reader's partition.
void WritePackageField(std::string const& path, amrex::MultiFab const& field,
                       bool vismf);
void ReadPackageField(std::string const& directory, std::string const& name,
                      amrex::MultiFab& field, bool vismf);
// The CPU preprocessor checks its final grid before allocating any field.
void CheckNativeFieldLayout(amrex::BoxArray const& boxes, int components);
// Metadata-only preflight on the I/O rank. The field owners verify payloads.
void CheckNativeField(std::string const& path, int components,
                      amrex::BoxArray const& expected);
} // namespace lbm3d::case_io::detail
#endif
