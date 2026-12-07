#ifndef LBM3D_REFLECTED_TRANSPORT_PACKAGE_H_
#define LBM3D_REFLECTED_TRANSPORT_PACKAGE_H_

#include <ReflectedTransportData.H>

#include <functional>
#include <string>
#include <vector>

namespace lbm3d::case_io {

// The optional callback identifies valid direct targets with zero fluid volume;
// only bounded subtraction tails may be folded into a reflected route there.
std::vector<TransportSourceData> MergeTransportSourceFragments(
    std::vector<TransportSourceFragment> fragments, Point3 const& cell_size,
    std::function<bool(CellIndex const&)> const& zero_fluid_direct_target = {});

// One file per valid BoxArray box, including empty boxes. The preprocessing
// owner writes it; any solver rank can later read that box after remapping.
// The case package writes Complete only after all these files are complete.
// Before writing, the producer must use the same thin-cell fluid classifier
// for swept supports and fluid volumes; this codec cannot repair a mismatch.
void WriteReflectedTransportBox(std::string const& directory,
                                ReflectedTransportBoxData box);
ReflectedTransportBoxData
ReadReflectedTransportBox(std::string const& directory, int level, int box_id);

} // namespace lbm3d::case_io

#endif
