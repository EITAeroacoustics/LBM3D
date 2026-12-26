#ifndef LBM3D_PEER_PAYLOAD_H_
#define LBM3D_PEER_PAYLOAD_H_

#include <AMReX_BLassert.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Vector.H>
#include <algorithm>
#include <cstddef>
#include <limits>

namespace lbm3d {

// Same 16 MiB wire limit for bytes and typed packets. Only individual
// messages narrow to int. Offsets and lengths are always element counts.
template <class T> struct PeerChunks {
  static constexpr std::size_t Width = (16 * 1024 * 1024) / sizeof(T);
  static_assert(Width && Width <= std::numeric_limits<int>::max());
  std::size_t length;

  constexpr std::size_t Count() const noexcept {
    return length / Width + (length % Width != 0);
  }

  template <class Visit> void ForEach(Visit visit) const {
    for (std::size_t i = 0; i < Count(); ++i) {
      auto const offset = i * Width;
      visit(offset, static_cast<int>(std::min(Width, length - offset)));
    }
  }
};

// Enumerate stable buffers in sender order. No allocation or throwing
// callbacks once posting starts. An empty send to self may already have
// been moved into the receive buffer. Idle ranks consume the same tag.
template <class T, class ForEach>
void ExchangePeerPayloads(
    T* incoming, amrex::Vector<amrex::ParallelDescriptor::Message>& requests,
    ForEach for_each) {
  namespace pd = amrex::ParallelDescriptor;
  AMREX_ALWAYS_ASSERT(requests.empty());
  auto const comm = pd::Communicator();
  int const self = pd::MyProc();
  std::size_t count = 0;
  for_each([&](int rank, T const*, std::size_t send, std::size_t,
               std::size_t receive) {
    if (rank == self) {
      AMREX_ALWAYS_ASSERT(!send || send == receive);
      return;
    }
    for (auto n : {send, receive}) {
      auto const chunks = PeerChunks<T>{n}.Count();
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          chunks <= requests.max_size() - count,
          "Distributed transport exceeds MPI request storage capacity.");
      count += chunks;
    }
  });
  requests.reserve(count);
  int const tag = pd::SeqNum();
  for_each([&](int rank, T const*, std::size_t, std::size_t first,
               std::size_t receive) {
    if (rank != self)
      PeerChunks<T>{receive}.ForEach([&](std::size_t offset, int n) {
        requests.push_back(
            pd::Arecv(incoming + first + offset, n, rank, tag, comm));
      });
  });
  for_each([&](int rank, T const* data, std::size_t send, std::size_t first,
               std::size_t) {
    if (rank == self) {
      if (send)
        std::copy_n(data, send, incoming + first);
      return;
    }
    PeerChunks<T>{send}.ForEach([&](std::size_t offset, int n) {
      requests.push_back(pd::Asend(data + offset, n, rank, tag, comm));
    });
  });
  for (auto& message : requests)
    message.wait();
  AMREX_ASSERT(static_cast<std::size_t>(requests.size()) == count);
  requests.clear();
}

} // namespace lbm3d
#endif
