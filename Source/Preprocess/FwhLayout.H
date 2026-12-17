#ifndef LBM3D_FWH_LAYOUT_H_
#define LBM3D_FWH_LAYOUT_H_
#include "FwhPreflight.H"
namespace lbm3d::preprocess::fwh {
struct Range {
  Id start, count;
};
using Selection = std::vector<Range>;
struct Layout {
  std::vector<Id> blocks, faces{0}, vertices{0}, references{0}, supports{0};
  Selection face_rows, vertex_rows, reference_rows, mixed_rows, support_rows;
  std::vector<std::size_t> owned;
  std::vector<Id> row;
  std::uint64_t row_digest = 0;
};
Layout Order(Surface&, InitialGrid const&);
} // namespace lbm3d::preprocess::fwh
#endif
