#ifndef LBM3D_FWH_TOPOLOGY_H_
#define LBM3D_FWH_TOPOLOGY_H_
#include "FwhGeometry.H"

namespace lbm3d::preprocess::fwh {
void CheckCollectively(Surface const& surface, std::string const& error);
void ValidateTopology(Surface& surface);
} // namespace lbm3d::preprocess::fwh
#endif
