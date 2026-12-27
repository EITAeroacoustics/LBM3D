#ifndef LBM3D_ARCHIVE_COLLECTIVES_H_
#define LBM3D_ARCHIVE_COLLECTIVES_H_
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Arena.H>
#include <AMReX_GpuAllocators.H>
#include <AMReX_PODVector.H>
#include <algorithm>
#include <bit>
#include <new>
#include <optional>
#include <span>
#include <cstdint>
#include <limits>
#include <string>

namespace lbm3d::case_io {
// Gather metadata into pageable host memory on the I/O rank only.
// Every rank contributes the same width, including empty owners.
template <class T> auto GatherRankValues(T* local, int width) {
  namespace pd = amrex::ParallelDescriptor;
  using Allocator = amrex::PolymorphicArenaAllocator<T>;
  amrex::PODVector<T, Allocator> gathered{Allocator{amrex::The_Cpu_Arena()}};
  if (pd::IOProcessor()) {
    try {
      gathered.resize(std::size_t(pd::NProcs()) * width,
                      amrex::GrowthStrategy::Exact);
    } catch (std::bad_alloc const&) {
      amrex::Abort("Insufficient memory for rank metadata.");
    }
  }
  pd::Gather(local, width, gathered.data(), width, pd::IOProcessorNumber());
  return gathered;
}

// Rows and file bytes have different limits. Check every addition before
// updating the prefix and optionally verify the caller's global byte count.
template <class T> T RankBase(T local, std::optional<T> total = {}) {
  namespace pd = amrex::ParallelDescriptor;
  static_assert(std::numeric_limits<T>::is_integer);
  if constexpr (std::numeric_limits<T>::is_signed)
    AMREX_ALWAYS_ASSERT(local >= 0);
  if (pd::NProcs() == 1) {
    AMREX_ALWAYS_ASSERT(!total || local == *total);
    return 0;
  }
  auto offsets = GatherRankValues(&local, 1);
  if (pd::IOProcessor()) {
    T sum = 0;
    for (auto& length : offsets) {
      T const value = length;
      AMREX_ALWAYS_ASSERT(value <= std::numeric_limits<T>::max() - sum);
      length = sum;
      sum += value;
    }
    AMREX_ALWAYS_ASSERT(!total || sum == *total);
  }
  T offset = 0;
  pd::Scatter(&offset, 1, offsets.data(), 1, pd::IOProcessorNumber());
  return offset;
}

inline constexpr int DigestBatch = 256;
// Each lane can hold NProcs() contributions without carrying into
// another lane or the sign bit. Its low bit recovers the global XOR.
inline void ReduceXor(std::span<std::uint64_t> words) {
  namespace pd = amrex::ParallelDescriptor;
  AMREX_ALWAYS_ASSERT(words.size() <= DigestBatch);
  if (words.empty() || pd::NProcs() == 1)
    return;
  int const bits = std::bit_width(static_cast<unsigned>(pd::NProcs()));
  int const lanes = std::numeric_limits<int>::digits / bits;
  int const n = (64 * int(words.size()) + lanes - 1) / lanes;
  int stack[64];
  int* counts = stack;
  using Allocator = amrex::PolymorphicArenaAllocator<int>;
  amrex::PODVector<int, Allocator> buffer{Allocator{amrex::The_Cpu_Arena()}};
  if (n > 64) {
    buffer.resize(n, amrex::GrowthStrategy::Exact);
    counts = buffer.data();
  }
  std::fill_n(counts, n, 0);
  int index = 0;
  for (auto word : words)
    for (int b = 0; b < 64; ++b, ++index)
      counts[index / lanes] |= int((word >> b) & 1u)
                               << ((index % lanes) * bits);

  pd::ReduceIntSum(counts, n);
  index = 0;
  for (auto& word : words) {
    word = 0;
    for (int b = 0; b < 64; ++b, ++index) {
      auto const count = counts[index / lanes] >> ((index % lanes) * bits);
      word |= std::uint64_t(count & 1) << b;
    }
  }
}
inline std::uint64_t GlobalXor(std::uint64_t word) {
  ReduceXor({&word, 1});
  return word;
}
// Keep the reduction separate so archive timing excludes message transfer.
inline int FirstFailure(bool failed) {
  namespace pd = amrex::ParallelDescriptor;
  int rank = failed ? pd::MyProc() : pd::NProcs();
  pd::ReduceIntMin(rank);
  return rank;
}
inline std::string FailureMessage(int owner, std::string const& local) {
  namespace pd = amrex::ParallelDescriptor;
  std::uint64_t length = local.size();
  pd::Bcast(&length, 1, owner);
  std::string text = pd::MyProc() == owner ? local : std::string(length, ' ');
  for (std::size_t first = 0; first < text.size();) {
    int n = static_cast<int>(std::min<std::size_t>(
        text.size() - first, std::numeric_limits<int>::max()));
    pd::Bcast(text.data() + first, n, owner);
    first += n;
  }
  return text;
}
} // namespace lbm3d::case_io
#endif
