#ifndef LBM3D_OWNED_RECORD_INDEX_H_
#define LBM3D_OWNED_RECORD_INDEX_H_

#include "RecordView.H"
#include <OwnedBoxes.H>
#include <AMReX_BLassert.H>
#include <AMReX_LayoutData.H>
#include <AMReX_ParallelDescriptor.H>
#include <algorithm>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace lbm3d::case_io {

template <class Block>
std::span<Block const> LocalRecords(amrex::LayoutData<Block> const& blocks) {
  return grid::LocalSlots(blocks);
}

template <class Block>
std::span<Block const> LocalRecords(std::vector<Block> const& blocks) {
  return blocks;
}

enum class InvalidRecord { Abort, Throw };

// A synchronous archive may revisit any owned box from sizing threads.
// Generated blocks stay in AMReX slot order. Only unordered SDK input
// needs a permutation of the local IDs, never an entry per global box.
class OwnedRecordIndex {
  amrex::FabArrayBase const* field_ = nullptr;
  std::vector<std::size_t> slots_;

  // The partition constructor lists owned IDs in increasing global order.
  std::size_t LocalSlot(int id) const {
    auto const& ids = layout.Ids();
    auto const it = std::lower_bound(ids.begin(), ids.end(), id);
    if (it == ids.end() || *it != id)
      throw std::out_of_range("No local slot for archive box.");
    return static_cast<std::size_t>(it - ids.begin());
  }

  static void Require(InvalidRecord invalid, bool ok, char const* why) {
    if (!ok && invalid == InvalidRecord::Throw)
      throw std::out_of_range(why);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ok, why);
  }

public:
  RecordLayout const layout;

  template <class Block>
  OwnedRecordIndex(amrex::BoxArray const& boxes,
                   amrex::DistributionMapping const& mapping,
                   amrex::LayoutData<Block> const& records,
                   InvalidRecord invalid = InvalidRecord::Abort)
      : field_(&records), layout(records) {
    Require(invalid,
            records.boxArray() == boxes && records.DistributionMap() == mapping,
            "Generated record layout mismatch.");
    auto const local = LocalRecords(records);
    auto const& ids = layout.Ids();
    Require(invalid, local.size() == ids.size(),
            "Unexpected team slots in generated records.");
    for (std::size_t i = 0; i < local.size(); ++i)
      Require(invalid, local[i].box_id == ids[i],
              "Generated record does not match its AMReX slot.");
  }

  template <class Block>
  OwnedRecordIndex(amrex::BoxArray const& boxes,
                   amrex::DistributionMapping const& mapping,
                   std::vector<Block> const& records,
                   InvalidRecord invalid = InvalidRecord::Abort)
      : layout(mapping) {
    Require(invalid, boxes.size() == mapping.size(),
            "Archive box mapping size mismatch.");
    int const rank = amrex::ParallelDescriptor::MyProc();
    // Missing records retain the one-past-end slot, checked by each writer.
    slots_.assign(layout.Ids().size(), records.size());
    for (std::size_t i = 0; i < records.size(); ++i) {
      int const id = records[i].box_id;
      Require(invalid, id >= 0 && id < boxes.size() && mapping[id] == rank,
              "Box records must be owned by the writing rank.");
      auto const local = LocalSlot(id);
      Require(invalid, slots_[local] == records.size(),
              "Duplicate archive box record.");
      slots_[local] = i;
    }
  }

  std::size_t operator[](int id) const {
    if (!field_)
      return slots_[LocalSlot(id)];
    int const slot = field_->localindex(id);
    if (slot < 0)
      throw std::out_of_range("No local AMReX slot for archive box.");
    return static_cast<std::size_t>(slot);
  }
};

} // namespace lbm3d::case_io
#endif
