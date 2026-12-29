#ifndef LBM3D_CASE_INPUT_H_
#define LBM3D_CASE_INPUT_H_

#include "CasePackage.H"
#include <AMReX_Vector.H>

namespace lbm3d {
namespace case_io::detail {
// Read immutable case or checkpoint metadata, including AMReX's final NUL.
void ReadArchiveText(std::string const& path, amrex::Vector<char>& bytes,
                     bool required = true);
} // namespace case_io::detail

// Internal handoff from package validation to solver planning. The SDK
// needs only the parsed package. Solver startup additionally consumes the
// exact verified bytes for AA identity and reuses the fixed geometries.
struct CaseInput {
  explicit CaseInput(std::string const& path);
  // Publish a fresh CPU field only after the entire level passed validation.
  static amrex::MultiFab
  LoadInitialMacros(CaseFiles const& files, int level,
                    amrex::BoxArray const& boxes,
                    amrex::DistributionMapping const& mapping);
  std::string directory;
  amrex::Vector<char> header;
  LoadedCasePackage package;
  std::vector<amrex::Geometry> geometries;

private:
  friend LoadedCasePackage ReadCasePackage(std::string const&);
  static LoadedCasePackage Read(std::string const& directory,
                                amrex::Vector<char>& buffer);
};
} // namespace lbm3d
#endif
