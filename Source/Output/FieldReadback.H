#ifndef LBM3D_FIELD_READBACK_H_
#define LBM3D_FIELD_READBACK_H_

#include "FieldBuffer.H"
#include <ArrayCapacity.H>
#include <CollectiveCallback.H>
#include <ArchiveCollectives.H>
#include <stdexcept>
#include <PhysicalPopulations.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace lbm3d {
// A serial field writer owns one tile and one batch. Grow only between
// completed batches. No old samples need to survive a resize.
struct FieldReadback {
  amrex::Gpu::PinnedVector<Moments> host;
  // Serial plane and volume writes also share one host encoding buffer.
  FieldBuffer<double> encoding;

  // Different plans can set the high-water marks of different arrays.
  // Never charge a second copy of a retained workspace.
  ArrayCapacity Planned(std::size_t tile, std::size_t batch, std::size_t kinds,
                        std::size_t encoded) const {
    auto bound = [](auto const& v, std::size_t count) {
      return count <= v.capacity()
                 ? CapacityBytes(v)
                 : ArrayCapacity::VectorBytes(count, sizeof(*v.data()));
    };
    return {std::max(encoding.CapacityBytes(),
                     ArrayCapacity::Bytes(encoded, sizeof(double))),
            bound(host, batch),
            ArrayCapacity::Sum(bound(m_device, tile), bound(m_kind, kinds))};
  }

  // Collective on first use of each plan, including empty owners. Only
  // reject hard limits. The free-memory snapshot may be shared across ranks.
  template <class Allocate>
  void Prepare(std::size_t tile, std::size_t batch, std::size_t kinds,
               std::size_t encoded, ArrayCapacity extra, int step,
               Allocate const& allocate) {
    auto bytes = Planned(tile, batch, kinds, encoded);
    bytes.Add(extra);
    auto limit = ArrayCapacity::limit;
#ifdef AMREX_USE_CUDA
    if (!amrex::The_Arena()->isHostAccessible())
      limit =
          std::min(limit, std::size_t(amrex::Gpu::Device::totalGlobalMem()));
#endif
    auto const rank = case_io::FirstFailure(
        bytes.HostBytes() > ArrayCapacity::limit || bytes.device > limit);
    if (rank != amrex::ParallelDescriptor::NProcs())
      throw std::runtime_error(
          "Scientific field workspace exceeds capacity on rank " +
          std::to_string(rank));

    auto grow = [](auto& v, std::size_t n) {
      if (v.size() < n) {
        v.clear();
        v.resize(n, amrex::GrowthStrategy::Exact);
      }
    };
    // The caller allocates its own local arrays at this same rendezvous.
    // Complete or reject all allocations before constructing a file.
    detail::CollectiveCallback(amrex::ParallelDescriptor::Communicator(),
                               "scientific readback", step, [&] {
                                 grow(m_device, tile);
                                 grow(host, batch);
                                 grow(m_kind, kinds);
                                 allocate();
                               });
  }

  std::size_t DeviceCapacityBytes() const {
    return CapacityBytes(m_device, m_kind);
  }

  // Geometry has already consumed the fractions. Only solid and covered
  // cells are excluded from moment reads. Keep positive cut cells.
  static std::vector<std::uint8_t>
  PackExclusions(std::span<std::uint8_t const> kinds) {
    std::vector<std::uint8_t> bits((kinds.size() + 7) / 8);
    for (std::size_t i = 0; i < kinds.size(); ++i)
      if (kinds[i] < 2)
        bits[i / 8] |= 1u << (i % 8);
    return bits;
  }

  // Add a nonempty run to a zero-initialized batch bitmap. Two runs can
  // share a boundary byte, so only overwrite complete interior bytes.
  static void ExcludeRange(std::uint8_t* bits, int offset, int length) {
    int const end = offset + length - 1;
    int const first = offset / 8, last = end / 8;
    auto const low = std::uint8_t(0xffu << (offset % 8));
    auto const high = std::uint8_t(0xffu >> (7 - end % 8));
    if (first == last) {
      bits[first] |= low & high;
    } else {
      bits[first] |= low;
      std::fill(bits + first + 1, bits + last, 0xff);
      bits[last] |= high;
    }
  }

  AMREX_GPU_HOST_DEVICE static bool Excluded(std::uint8_t const* bits,
                                             std::size_t i) noexcept {
    return (bits[i / 8] >> (i % 8)) & 1;
  }

  // Planes upload a tile. Volumes upload a batch and pass its tile spans.
  // The input must remain valid until the writer waits for this stream.
  std::uint8_t const* UploadAsync(std::span<std::uint8_t const> kinds) {
    if (kinds.empty())
      return nullptr;
    AMREX_ALWAYS_ASSERT(kinds.size() <= m_kind.size());
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, kinds.begin(), kinds.end(),
                          m_kind.begin());
    return m_kind.data();
  }

  // A single stream orders each copy before the next tile overwrites
  // device. Host ranges must be disjoint until the caller waits.
  template <bool Bitmap = false>
  void GatherAsync(DistributionFab const& state,
                   PhysicalPopulationReader const& reader, int local,
                   amrex::Box const& box, std::uint8_t const* kinds,
                   std::size_t offset, std::size_t count = 0,
                   std::uint16_t const* visible = nullptr,
                   std::size_t first_bit = 0) {
    auto const points = std::size_t(box.numPts());
    if (!count)
      count = points;
    AMREX_ALWAYS_ASSERT(count <= points && count <= m_device.size() &&
                        offset <= host.size() && count <= host.size() - offset);
    auto field = state.atLocalIdx(local).const_array();
    double const nan = std::numeric_limits<double>::quiet_NaN();
    auto values = m_device.data();
    if (count < points) {
      // Both resident and uploaded plane offsets follow static mesh order.
      AMREX_ALWAYS_ASSERT(visible || kinds);
      auto const indexer = amrex::BoxIndexer(box);
      amrex::ParallelFor(int(count), [=] AMREX_GPU_DEVICE(int q) noexcept {
        auto const cell = indexer(visible ? visible[q] : kinds[q]);
        values[q] = reader.ReadMoments(field, local, cell.x, cell.y, cell.z);
      });
    } else {
      amrex::ParallelFor(
          box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            auto q = box.index(amrex::IntVect(i, j, k));
            // Plane bits start at zero even inside a batch. Volume bits
            // span tiles and can start partway through a byte.
            bool const excluded =
                Bitmap ? Excluded(kinds, first_bit + q) : kinds && kinds[q] < 2;
            values[q] = excluded ? Moments{nan, nan, nan, nan}
                                 : reader.ReadMoments(field, local, i, j, k);
          });
    }
    amrex::Gpu::copyAsync(amrex::Gpu::deviceToHost, m_device.begin(),
                          m_device.begin() + count, host.begin() + offset);
  }

private:
  amrex::Gpu::DeviceVector<Moments> m_device;
  amrex::Gpu::DeviceVector<std::uint8_t> m_kind;
};
} // namespace lbm3d
#endif
