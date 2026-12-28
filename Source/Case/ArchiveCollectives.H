#ifndef LBM3D_ARCHIVE_COLLECTIVES_H_
#define LBM3D_ARCHIVE_COLLECTIVES_H_
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Arena.H>
#include <AMReX_GpuAllocators.H>
#include <AMReX_PODVector.H>
#include <algorithm>
#include <array>
#include <bit>
#include <new>
#include <optional>
#include <span>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace lbm3d::case_io {
// AMReX ReadAndBcastFile appends a NUL and Bcast requires count < INT_MAX.
inline constexpr std::uintmax_t max_broadcast_bytes =
    std::numeric_limits<int>::max() - 1;
constexpr bool FitsBroadcastText(std::uintmax_t bytes) {
  return bytes < max_broadcast_bytes;
}

// Archive staging is filled on the host and never requires pinned memory.
// Create these arrays during the AMReX session, including on empty ranks.
template <class T>
using HostBuffer = amrex::PODVector<T, amrex::PolymorphicArenaAllocator<T>>;

template <class T> HostBuffer<T> HostStorage() {
  return HostBuffer<T>{
      amrex::PolymorphicArenaAllocator<T>{amrex::The_Cpu_Arena()}};
}

// Gather metadata into pageable host memory on the I/O rank only.
// Every rank contributes the same width, including empty owners.
template <class T> auto GatherRankValues(T* local, int width) {
  namespace pd = amrex::ParallelDescriptor;
  auto gathered = HostStorage<T>();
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
template <class T, std::size_t N>
std::array<T, N> RankOffsets(std::array<T, N> local, T const* total) {
  namespace pd = amrex::ParallelDescriptor;
  static_assert(std::numeric_limits<T>::is_integer && N > 0 && N <= 3);
  if constexpr (std::numeric_limits<T>::is_signed)
    for (auto value : local)
      AMREX_ALWAYS_ASSERT(value >= 0);
  if (pd::NProcs() == 1) {
    AMREX_ALWAYS_ASSERT(!total ||
                        std::equal(local.begin(), local.end(), total));
    return {};
  }
  auto offsets = GatherRankValues(local.data(), N);
  if (pd::IOProcessor()) {
    std::array<T, N> sum{};
    for (std::size_t i = 0; i < offsets.size(); ++i) {
      T& next = sum[i % N];
      auto const length = offsets[i];
      AMREX_ALWAYS_ASSERT(length <= std::numeric_limits<T>::max() - next);
      offsets[i] = next;
      next += length;
    }
    AMREX_ALWAYS_ASSERT(!total || std::equal(sum.begin(), sum.end(), total));
  }
  pd::Scatter(local.data(), N, offsets.data(), N, pd::IOProcessorNumber());
  return local;
}

template <class T> T RankBase(T local, std::optional<T> total = {}) {
  return RankOffsets(std::array{local}, total ? &*total : nullptr)[0];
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
  auto buffer = HostStorage<int>();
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
    int n = static_cast<int>(
        std::min<std::size_t>(text.size() - first, max_broadcast_bytes));
    pd::Bcast(text.data() + first, n, owner);
    first += n;
  }
  return text;
}
// Agree on a rank-local failure before the next collective. Any internal
// communication must already be complete on both normal and exceptional exit.
template <class F> void RunLocalArchiveStep(std::string const& path, F&& work) {
  std::string reason;
  try {
    work();
  } catch (std::exception const& e) {
    reason = *e.what() ? e.what() : "unknown error";
  } catch (...) {
    reason = "unknown error";
  }
  int failed = FirstFailure(!reason.empty());
  if (failed != amrex::ParallelDescriptor::NProcs())
    throw std::runtime_error(path + " on rank " + std::to_string(failed) +
                             ": " + FailureMessage(failed, reason));
}
} // namespace lbm3d::case_io
#endif
