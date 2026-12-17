#ifndef LBM3D_CASE_IO_FWH_PACKAGE_H_
#define LBM3D_CASE_IO_FWH_PACKAGE_H_

#include "CasePackage.H"
#include <FwhStencil.H>
#include <AMReX_DistributionMapping.H>
#include <map>

namespace lbm3d::case_io {
struct FwhPoint {
  std::int64_t id;
  std::array<double, 3> centroid;
  amrex::IntVect cell;
  int level = 0;
  FwhStencil stencil{};
};
// Layout 3 binds the canonical HDF5 attributes once, after the distributed
// row reduction. Ordered keys and explicit lengths keep the ID rank
// independent.
struct FwhDescription {
  std::map<std::string, std::string> text;
  std::map<std::string, std::vector<double>> numbers;
  std::uint8_t search_explicit = 0;
  std::string Bind(std::uint64_t rows) const;
};
// Transient rank-local topology for one output segment. Connectivity
// already addresses the new vertex rows, offsets still start at zero.
struct FwhMesh : FwhDescription {
  int cut_level = 0;
  std::string identity;
  std::int64_t vertex_begin = 0, vertex_count = 0;
  std::vector<std::int64_t> vertex_ids, offsets, connectivity;
  std::vector<std::uint8_t> patches;
  std::vector<double> vertices, areas;
};
// Collective. Return only the current owner's samples in stable ID order.
// Validate the oriented geometry against the manifest before releasing it.
std::vector<FwhPoint>
ReadFwhPoints(std::string const& directory, LoadedCasePackage const& package,
              FwhEntry const& entry,
              std::vector<amrex::DistributionMapping> const& mappings,
              FwhMesh* mesh = nullptr);
} // namespace lbm3d::case_io
#endif
