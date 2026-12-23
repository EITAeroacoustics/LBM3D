#ifndef LBM3D_OWNED_RECORD_INDEX_H_
#define LBM3D_OWNED_RECORD_INDEX_H_

#include <AMReX_BLassert.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_ParallelDescriptor.H>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace lbm3d::case_io {

enum class InvalidRecord { Abort, Throw };

// SDK input may be unordered. Archive callbacks can revisit any owned box,
// including from sizing threads. Missing records keep the one-past-end slot
// so each writer checks coverage at its original failure boundary.
template <class Block>
std::vector<std::size_t>
OwnedRecordIndex(amrex::BoxArray const& boxes,
                 amrex::DistributionMapping const& mapping,
                 std::vector<Block> const& records,
                 InvalidRecord on_error = InvalidRecord::Abort) {
  auto require = [on_error](bool ok, char const* why) {
    if (!ok && on_error == InvalidRecord::Throw)
      throw std::out_of_range(why);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ok, why);
  };
  require(boxes.size() == mapping.size(), "Archive box mapping size mismatch.");
  int const rank = amrex::ParallelDescriptor::MyProc();
  std::vector<std::size_t> slots(boxes.size(), records.size());
  for (std::size_t i = 0; i < records.size(); ++i) {
    int const id = records[i].box_id;
    require(id >= 0 && id < boxes.size() && mapping[id] == rank,
            "Box records must be owned by the writing rank.");
    require(slots[id] == records.size(), "Duplicate archive box record.");
    slots[id] = i;
  }
  return slots;
}

} // namespace lbm3d::case_io
#endif
