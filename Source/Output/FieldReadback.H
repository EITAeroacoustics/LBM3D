#ifndef LBM3D_FIELD_READBACK_H_
#define LBM3D_FIELD_READBACK_H_

#include "FieldBuffer.H"
#include <PhysicalPopulations.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace lbm3d {
// A serial field writer owns one tile and one batch. Grow only between
// completed batches. No old samples need to survive a resize.
struct FieldReadback {
  amrex::Gpu::PinnedVector<Moments> host;
  // Serial plane and volume writes also share one host encoding buffer.
  FieldBuffer<double> encoding;

  void Prepare(std::size_t tile, std::size_t batch, std::size_t kinds) {
    auto grow = [](auto& v, std::size_t n) {
      if (v.size() < n) {
        v.clear();
        v.resize(n, amrex::GrowthStrategy::Exact);
      }
    };
    grow(m_device, tile);
    grow(host, batch);
    grow(m_kind, kinds);
  }

  std::size_t DeviceCapacityBytes() const {
    return m_device.capacity() * sizeof(Moments) + m_kind.capacity();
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
                   std::uint16_t const* visible = nullptr) {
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
            // Covered (0) and solid (1) cells have no physical sample.
            // Packed exclusions span tiles, including partial bytes.
            auto const bit = offset + q;
            bool const excluded = Bitmap ? (kinds[bit / 8] >> (bit % 8)) & 1
                                         : kinds && kinds[q] < 2;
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
