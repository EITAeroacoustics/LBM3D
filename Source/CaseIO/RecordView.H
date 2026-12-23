#ifndef LBM3D_RECORD_VIEW_H_
#define LBM3D_RECORD_VIEW_H_
#include <AMReX_DistributionMapping.H>
#include <functional>
#include <string>
#include <string_view>

namespace lbm3d::case_io {
// Borrow one verified record until the callback returns. Small records share
// a bounded read buffer. A larger record is read into one contiguous block.
using RecordView = std::function<void(int, std::string_view)>;
// Limit only coalesced reads. Surface support expands into stencils while
// the input is live, so it uses a smaller batch than ordinary records.
enum class RecordBatch { SurfaceSupport, Standard };
void ReadRecordViews(std::string const& path,
                     amrex::DistributionMapping const& mapping,
                     RecordView const& consume,
                     RecordBatch batch = RecordBatch::SurfaceSupport);
} // namespace lbm3d::case_io
#endif
