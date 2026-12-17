#ifndef LBM3D_FWH_STORAGE_H_
#define LBM3D_FWH_STORAGE_H_
#include <cstdint>
#include <string>
namespace lbm3d {
struct LoadedCasePackage;
namespace fwh {
using Bytes = std::int64_t;
void CheckpointPayload(LoadedCasePackage const&, Bytes& even, Bytes& extra);
} // namespace fwh
} // namespace lbm3d
#endif
