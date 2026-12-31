#ifndef LBM3D_ARRAY_CAPACITY_H_
#define LBM3D_ARRAY_CAPACITY_H_
#include <AMReX_Arena.H>
#ifdef AMREX_USE_GPU
#include <AMReX_GpuDevice.H>
#endif
#include <algorithm>
#include <cstddef>
#include <limits>
namespace lbm3d {
struct ArrayCapacity {
  std::size_t host = 0, pinned = 0, device = 0;

  // The preflight accumulator stores pageable and pinned bytes separately.
  // Saturate instead of throwing locally before collective error agreement.
  static constexpr auto limit =
      std::size_t(std::numeric_limits<std::ptrdiff_t>::max());
  static constexpr std::size_t Bytes(std::size_t n, std::size_t width) {
    return n && width > limit / n ? limit + 1 : n * width;
  }
  static constexpr std::size_t Sum(std::size_t a, std::size_t b) {
    return a > limit || b > limit - a ? limit + 1 : a + b;
  }
  // Exact suppresses growth slack, but CArena can return an aligned
  // allocation. Round each device or pinned vector separately, never a
  // concatenated payload. Bound arrays use their actual capacity instead.
  static std::size_t VectorBytes(std::size_t n, std::size_t width) {
    auto const bytes = Bytes(n, width);
#ifdef AMREX_USE_GPU
    if (bytes && bytes <= limit)
      return Sum(amrex::Arena::align(bytes), 0);
#endif
    return bytes;
  }
  std::size_t HostBytes() const { return Sum(host, pinned); }
  // Plans track buffer roles even on CPU. Fold them into host memory only
  // when checking the address range or reporting physical storage.
  ArrayCapacity Physical() const {
#ifdef AMREX_USE_GPU
    return *this;
#else
    return {Sum(HostBytes(), device)};
#endif
  }
  void Add(ArrayCapacity const& other) {
    host = Sum(host, other.host);
    pinned = Sum(pinned, other.pinned);
    device = Sum(device, other.device);
  }
  // Mutually exclusive uses of the same workspace.
  void Peak(ArrayCapacity const& other) {
    host = std::max(host, other.host);
    pinned = std::max(pinned, other.pinned);
    device = std::max(device, other.device);
  }
};

namespace detail {
// Only dedicated device storage has a separate physical bound. A snapshot
// of free memory is not a hard limit for a plan that runs in a later phase.
inline std::size_t DeviceByteLimit() {
#ifdef AMREX_USE_GPU
  if (!amrex::The_Arena()->isHostAccessible())
    return std::min(ArrayCapacity::limit,
                    std::size_t(amrex::Gpu::Device::totalGlobalMem()));
#endif
  return ArrayCapacity::limit;
}

// Local predicate only. Callers coordinate failures at their own rendezvous.
inline bool FitsArrayBudget(ArrayCapacity const& bytes,
                            std::size_t device_limit,
                            std::size_t pinned_limit = ArrayCapacity::limit) {
  return bytes.Physical().HostBytes() <= ArrayCapacity::limit &&
         bytes.pinned <= pinned_limit &&
         bytes.device <= std::min(ArrayCapacity::limit, device_limit);
}
} // namespace detail

// Retained array capacity after binding or the first successful frame.
// Only the owner counts a shared buffer. No device reads or collectives.
template <class... Arrays> std::size_t CapacityBytes(Arrays const&... arrays) {
  std::size_t total = 0;
  ((total = ArrayCapacity::Sum(
        total,
        ArrayCapacity::Bytes(arrays.capacity(), sizeof(*arrays.data())))),
   ...);
  return total;
}

} // namespace lbm3d
#endif
