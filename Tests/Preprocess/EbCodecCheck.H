#ifndef LBM3D_TESTS_EB_CODEC_CHECK_H_
#define LBM3D_TESTS_EB_CODEC_CHECK_H_

#include <BlockArchive.H>
#include <EbBlockCodec.H>
#include <algorithm>
#include <limits>
#include <span>
#include <string_view>

namespace lbm3d::tests {

// T70 only. Check directly against the archived V25 bytes, including when
// the original writer used ostream and the reader repartitioned the boxes.
inline void CheckEbCodec(std::string const& directory,
                         std::vector<case_io::EbBlock> const& blocks, int level,
                         int subdivisions, amrex::Geometry const& geometry,
                         amrex::BoxArray const& boxes,
                         amrex::DistributionMapping const& mapping) {
  std::size_t checked = 0;
  auto scratch = case_io::HostStorage<char>();
  case_io::ReadRecordViews(
      directory + "/EB2", mapping,
      [&](int id, std::string_view original) {
        auto const block = std::lower_bound(
            blocks.begin(), blocks.end(), id,
            [](auto const& b, int key) { return b.box_id < key; });
        AMREX_ALWAYS_ASSERT(block != blocks.end() && block->box_id == id);
        auto encode = [&](auto& destination) {
          case_io::detail::EbBlockCodec codec(destination);
          codec.Transfer(*block, level, subdivisions, geometry, boxes);
        };
        case_io::detail::EbBlockSize size;
        encode(size);
        constexpr auto limit = std::numeric_limits<std::ptrdiff_t>::max();
        AMREX_ALWAYS_ASSERT(size.bytes == original.size() &&
                            size.bytes >= sizeof(std::uint64_t) &&
                            size.bytes <= limit - 2);
        // Exercise unaligned spans with guards on both sides.
        scratch.resize(original.size() + 2, amrex::GrowthStrategy::Exact);
        std::span<char> buffer(scratch.data(), scratch.size());
        buffer.front() = buffer.back() = '#';
        auto out = buffer.subspan(1, original.size());
        encode(out);
        AMREX_ALWAYS_ASSERT(std::string_view(out.data(), out.size()) ==
                            original);
        AMREX_ALWAYS_ASSERT(buffer.front() == '#' && buffer.back() == '#');
        if (checked++ != 0)
          return;
        auto reject = [&](auto destination, std::string_view reason) {
          try {
            encode(destination);
          } catch (std::runtime_error const& error) {
            AMREX_ALWAYS_ASSERT(std::string_view(error.what()).find(reason) !=
                                std::string_view::npos);
            return;
          }
          amrex::Abort("Unexpected EB2 codec success");
        };
        out.back() ^= 1;
        reject(out.first(out.size() - 1), "incomplete I/O");
        AMREX_ALWAYS_ASSERT(out.back() != original.back());
        reject(buffer.subspan(1), "record size mismatch");
        reject(case_io::detail::EbBlockSize{limit - size.bytes + 1},
               "record size overflow");
      },
      case_io::RecordBatch::Standard);
  AMREX_ALWAYS_ASSERT(checked == blocks.size());
}
} // namespace lbm3d::tests
#endif
