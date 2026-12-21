#ifndef LBM3D_GRID_QUERY_H_
#define LBM3D_GRID_QUERY_H_

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_ParallelDescriptor.H>
#include <limits>
#include <string>

namespace lbm3d::grid {

// Validate externally supplied layouts once, before any lookup or routing.
// Sparse levels may leave holes. Each covered cell needs exactly one owner.
inline std::string CellLayoutError(amrex::BoxArray const& boxes,
                                   amrex::DistributionMapping const& mapping,
                                   amrex::Box const* domain = nullptr) {
  if (boxes.empty() || boxes.size() > std::numeric_limits<int>::max() ||
      !boxes.ixType().cellCentered() || mapping.size() != boxes.size())
    return "invalid cell-centered grid or mapping size";
  if (domain && (!domain->ok() || !domain->cellCentered()))
    return "invalid grid domain";
  int const ranks = amrex::ParallelDescriptor::NProcs();
  for (int id = 0; id < boxes.size(); ++id) {
    auto const box = boxes[id];
    if (!box.ok() || (domain && !domain->contains(box)))
      return "invalid or out-of-domain grid box " + std::to_string(id);
    if (mapping[id] < 0 || mapping[id] >= ranks)
      return "invalid grid owner for box " + std::to_string(id);
  }
  if (!boxes.isDisjoint())
    return "overlapping grid boxes";
  return {};
}

} // namespace lbm3d::grid
#endif
