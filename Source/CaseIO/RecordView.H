#ifndef LBM3D_RECORD_VIEW_H_
#define LBM3D_RECORD_VIEW_H_
#include <AMReX_DistributionMapping.H>
#include <AMReX_Vector.H>
#include <functional>
#include <string>
#include <string_view>

namespace amrex {
class FabArrayBase;
}

namespace lbm3d::case_io {
// Borrow one fixed partition for a sequence of synchronous record reads.
// Before field allocation, collect its local IDs once. A live FAB layout
// already owns that list unless it also includes other team members.
class RecordLayout {
public:
  RecordLayout(amrex::DistributionMapping const&);
  explicit RecordLayout(amrex::FabArrayBase const&);
  amrex::Vector<int> const& Ids() const { return borrowed ? *borrowed : owned; }
  amrex::DistributionMapping const& mapping;

private:
  amrex::Vector<int> owned;
  amrex::Vector<int> const* borrowed = nullptr;
};

// Borrow one verified record until the callback returns. Small records share
// a bounded read buffer. A larger record is read into one contiguous block.
using RecordView = std::function<void(int, std::string_view)>;
// Limit only coalesced reads. Surface support expands into stencils while
// the input is live, so it uses a smaller batch than ordinary records.
enum class RecordBatch { SurfaceSupport, Standard };
void ReadRecordViews(std::string const& path, RecordLayout const& layout,
                     RecordView const& consume,
                     RecordBatch batch = RecordBatch::SurfaceSupport);
} // namespace lbm3d::case_io
#endif
