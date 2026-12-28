#ifndef LBM3D_IBM_MPI_OFFSETS_H_
#define LBM3D_IBM_MPI_OFFSETS_H_

#include <PeerLayout.H>
#include <AMReX_BLassert.H>
#include <AMReX_ParallelDescriptor.H>
#include <PeerPayload.H>
#include <new>
#include <stdexcept>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace lbm3d::ibm::detail {

// Cache each destination at its only ownership lookup. Consume this flat
// staging list before exchanging payloads, preserving input order within
// each rank. Width bounds later int indexing (e.g. velocity components),
// not bytes. The peer transport chunks byte spans using size_t offsets.
template <class T> using RankedRecords = std::vector<std::pair<int, T>>;

template <class T>
std::vector<int> GroupByRank(RankedRecords<T> records, std::vector<T>& values,
                             int width = 1) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      records.size() <= std::size_t(std::numeric_limits<int>::max()) &&
          peer_layout::Fits(0, static_cast<int>(records.size()), width),
      "Reflected exchange exceeds MPI count range.");
  std::vector<int> cursor(amrex::ParallelDescriptor::NProcs());
  for (auto const& entry : records) {
    AMREX_ALWAYS_ASSERT(std::size_t(entry.first) < cursor.size());
    ++cursor[entry.first];
  }
  std::vector<int> offsets;
  offsets.reserve(cursor.size() + 1);
  int const total = peer_layout::ScaleCounts(cursor, offsets, 1);
  cursor = offsets;
  offsets.push_back(total);
  values.resize(total);
  for (auto const& [rank, value] : records)
    values[cursor[rank]++] = value;
  return offsets;
}

inline void CheckMpiOffsets(std::vector<int> const& offsets, int stride) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      offsets.size() == std::size_t(amrex::ParallelDescriptor::NProcs()) + 1 &&
          offsets.front() == 0 &&
          std::is_sorted(offsets.begin(), offsets.end()) &&
          peer_layout::Fits(0, offsets.back(), stride),
      "Invalid IBM MPI offsets or payload width.");
}

inline std::vector<int> RecordCounts(std::vector<int> const& offsets,
                                     int stride) {
  CheckMpiOffsets(offsets, stride);
  std::vector<int> counts(offsets.size() - 1);
  for (std::size_t r = 0; r < counts.size(); ++r)
    counts[r] = offsets[r + 1] - offsets[r];
  return counts;
}

// Initialization uses global AMReX rank order, including empty peers. Keep
// offsets in records so one-to-one replies can reverse them at a new width.
inline std::vector<int> ReceiveOffsets(std::vector<int> const& send,
                                       char const* error,
                                       int max_width = 1) try {
  auto const counts = RecordCounts(send, max_width);
  std::vector<int> offsets(send.size());
  peer_layout::ExchangeCounts(counts, std::span<int>(offsets).subspan(1));
  for (std::size_t i = 1; i < offsets.size(); ++i) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        peer_layout::Fits(offsets[i - 1], offsets[i], max_width), error);
    offsets[i] += offsets[i - 1];
  }
  return offsets;
} catch (std::bad_alloc const&) {
  amrex::Abort("Insufficient memory for reflected exchange counts.");
  throw;
}

// Use the shared AMReX chunked exchange for packed masks and records.
// Bound packed int fields separately from byte counts. Both vectors must
// fit their allocator before any byte offsets are evaluated.
template <int fields = 1, class T>
void AppendPayload(std::vector<T> const& values,
                   std::vector<int> const& outgoing,
                   std::vector<int> const& incoming,
                   std::vector<T>& result) try {
  static_assert(std::is_trivially_copyable_v<T>);
  constexpr bool integers = std::is_same_v<T, int>;
  static_assert(fields > 0 && (integers || fields == 1));
  AMREX_ALWAYS_ASSERT(
      &values != &result && outgoing.size() == incoming.size() &&
      outgoing.size() == std::size_t(amrex::ParallelDescriptor::NProcs()) + 1 &&
      values.size() == std::size_t(outgoing.back()) * fields);
  CheckMpiOffsets(outgoing, fields);
  CheckMpiOffsets(incoming, fields);
  // Keep receive displacements relative to the new tail. Resizing can move
  // the local prefix, so take the destination only after the final resize.
  auto const prefix = result.size();
  auto const count = std::size_t(incoming.back()) * fields;
  AMREX_ALWAYS_ASSERT(count <= result.max_size() - prefix);
  result.resize(prefix + count);
  amrex::Vector<amrex::ParallelDescriptor::Message> requests;
  auto* tail =
      count ? reinterpret_cast<char*>(result.data() + prefix) : nullptr;
  ExchangePeerPayloads(tail, requests, [&](auto visit) {
    constexpr std::size_t bytes = sizeof(T) * fields;
    auto const* data = reinterpret_cast<char const*>(values.data());
    for (int r = 0; r < amrex::ParallelDescriptor::NProcs(); ++r) {
      auto const send = (outgoing[r + 1] - outgoing[r]) * bytes;
      auto const recv = (incoming[r + 1] - incoming[r]) * bytes;
      if (send || recv)
        visit(r, send ? data + outgoing[r] * bytes : nullptr, send,
              incoming[r] * bytes, recv);
    }
  });
} catch (std::bad_alloc const&) {
  amrex::Abort("Insufficient memory for reflected exchange payloads.");
} catch (std::length_error const&) {
  amrex::Abort("Reflected exchange exceeds request storage capacity.");
}

template <int fields = 1, class T>
std::vector<T> ExchangePayload(std::vector<T> const& values,
                               std::vector<int> const& outgoing,
                               std::vector<int> const& incoming) {
  std::vector<T> result;
  AppendPayload<fields>(values, outgoing, incoming, result);
  return result;
}

} // namespace lbm3d::ibm::detail

#endif
