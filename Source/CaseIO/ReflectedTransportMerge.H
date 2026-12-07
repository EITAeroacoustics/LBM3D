#ifndef LBM3D_REFLECTED_TRANSPORT_MERGE_H_
#define LBM3D_REFLECTED_TRANSPORT_MERGE_H_

#include <ReflectedTransportData.H>

#include <functional>
#include <vector>

namespace lbm3d::case_io {

// Merge geometric fragments into validated per-source transport records.
// The optional callback identifies valid direct targets with zero fluid
// volume; only bounded subtraction tails may be folded into a reflected route.
std::vector<TransportSourceData> MergeTransportSourceFragments(
    std::vector<TransportSourceFragment> fragments, Point3 const& cell_size,
    std::function<bool(CellIndex const&)> const& zero_fluid_direct_target = {});

} // namespace lbm3d::case_io

#endif
