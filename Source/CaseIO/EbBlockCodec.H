#ifndef LBM3D_EB_BLOCK_CODEC_H_
#define LBM3D_EB_BLOCK_CODEC_H_

#include <EbPackage.H>
#include <cmath>
#include <cstring>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <unordered_set>

namespace lbm3d::case_io::detail {

// Count via the same schema, including the trailing digest. Validation
// still runs before the collective open. No payload or hash is built here.
struct EbBlockSize {
  std::uint64_t bytes = 0;
};

// Fixed-width scalars only. The magic also detects wrong byte order.
// The digest covers the header, all counts and all payload bytes.
template <class Stream> class EbBlockCodec {
  static constexpr bool reading = std::is_same_v<Stream, std::string_view>;
  static constexpr bool sizing = std::is_same_v<Stream, EbBlockSize>;
  static_assert(reading || sizing || std::is_same_v<Stream, std::span<char>>);
  // Each archive callback lends one record. Advance only our local view.
  std::conditional_t<sizing, Stream&, Stream> m_stream;
  std::uint64_t m_digest = 14695981039346656037ULL;

  static void Check(bool valid, char const* reason) {
    if (!valid)
      throw std::runtime_error(std::string("V24 EB2 block: ") + reason);
  }

  template <class T> void Scalar(T& value) {
    using Value = std::remove_const_t<T>;
    static_assert(sizeof(int) == 4 && sizeof(double) == 8);
    static_assert(std::is_same_v<Value, int> || std::is_same_v<Value, double> ||
                  std::is_same_v<Value, std::uint64_t>);
    if constexpr (sizing) {
      constexpr auto limit = std::numeric_limits<std::ptrdiff_t>::max();
      Check(m_stream.bytes <= limit - sizeof(value), "record size overflow");
      m_stream.bytes += sizeof(value);
    } else {
      Check(m_stream.size() >= sizeof(value), "incomplete I/O");
      // Fixed-width scalars can start at unaligned record offsets.
      if constexpr (reading) {
        std::memcpy(&value, m_stream.data(), sizeof(value));
        m_stream.remove_prefix(sizeof(value));
      } else {
        std::memcpy(m_stream.data(), &value, sizeof(value));
        m_stream = m_stream.subspan(sizeof(value));
      }
    }
    if constexpr (std::is_same_v<Value, double>)
      Check(std::isfinite(value), "non-finite value");
    if constexpr (!sizing) {
      auto const* bytes = reinterpret_cast<unsigned char const*>(&value);
      for (std::size_t i = 0; i < sizeof(value); ++i)
        m_digest = (m_digest ^ bytes[i]) * 1099511628211ULL;
    }
  }
  template <class T> void Match(T expected) {
    T value = expected;
    Scalar(value);
    Check(value == expected, "incompatible geometry, version or checksum");
  }
  template <class Array> void Values(Array& values) {
    for (auto& value : values)
      Scalar(value);
  }
  template <class Moment> void Support(Moment& moment) {
    Scalar(moment.volume);
    Values(moment.first_moment);
    Check(moment.volume >= 0., "negative support");
  }
  template <class List> void Count(List& list, std::uint64_t limit) {
    std::uint64_t count = list.size();
    Scalar(count);
    Check(count <= limit, "invalid record count");
    if constexpr (reading)
      list.resize(count);
  }

public:
  explicit EbBlockCodec(Stream& stream) : m_stream(stream) {}
  template <class Block>
  void Transfer(Block& block, int level, int subdivisions,
                amrex::Geometry const& geometry, amrex::BoxArray const& boxes) {
    auto const& box = boxes[block.box_id];
    constexpr std::uint64_t standard = 0x4542325f56323001ULL;
    std::uint64_t magic = standard;
    Scalar(magic);
    Check(magic == standard,
          "unsupported EB block schema, regenerate the fixed STL package "
          "without curved wall sampling or guards");
    Match(level);
    Match(subdivisions);
    Match(int(block.box_id));
    for (int d = 0; d < 3; ++d) {
      Match(box.smallEnd(d));
      Match(box.bigEnd(d));
      Match(geometry.ProbLo(d));
      Match(geometry.CellSize(d));
    }
    // Most route targets and gradient neighbors remain in the source box.
    // Only cross-box cells need a lookup against the sparse level.
    auto covered = [&](CellIndex const& cell) {
      amrex::IntVect const iv(cell);
      return box.contains(iv) || boxes.contains(iv);
    };
    // Box offsets are unique only inside this block. Store just the recorded
    // offsets and keep validation in archive order.
    auto const points = box.numPts();
    Count(block.boundaries, points);
    std::unordered_set<amrex::Long> cells;
    if (!block.boundaries.empty())
      cells.reserve(block.boundaries.size());
    for (auto& boundary : block.boundaries) {
      Values(boundary.cell);
      amrex::IntVect const iv(boundary.cell);
      Check(box.contains(iv) && cells.insert(box.index(iv)).second,
            "invalid boundary cell");
      Scalar(boundary.area);
      Check(boundary.area > 0., "invalid boundary area");
      Values(boundary.centroid);
      Values(boundary.normal);
      Values(boundary.aperture);
      for (double fraction : boundary.aperture)
        Check(fraction >= 0. && fraction <= 1., "invalid aperture");
      for (auto& face : boundary.face_centroid)
        Values(face);
    }
    cells.clear();
    Count(block.sources, points);
    if (block.sources.size() > block.boundaries.size())
      cells.reserve(block.sources.size());
    for (auto& source : block.sources) {
      Values(source.source);
      amrex::IntVect const iv(source.source);
      Check(box.contains(iv) && cells.insert(box.index(iv)).second,
            "invalid source cell");
      Support(source.fluid);
      Check(source.fluid.volume > 0., "solid source");
      bool active = false;
      for (int q = 1; q < d3q19::ndir; ++q) {
        auto& dir = source.directions[q];
        Count(dir.routes, 27 * (subdivisions + 1));
        if (dir.routes.empty())
          continue;
        active = true;
        Support(dir.impulse_support);
        Values(dir.impulse_second);
        double impulse = 0.;
        for (auto& route : dir.routes) {
          Values(route.target);
          Scalar(route.outgoing_direction);
          Scalar(route.reflections);
          Check(route.reflections >= 0 && route.reflections <= subdivisions &&
                    route.outgoing_direction ==
                        (route.reflections % 2 ? d3q19::opposite[q] : q) &&
                    covered(route.target),
                "invalid target or reflection parity");
          Support(route.departure);
          Support(route.arrival);
          Support(route.first_contact);
          Check(route.departure.volume > 0. &&
                    route.departure.volume == route.arrival.volume &&
                    route.first_contact.volume ==
                        (route.reflections ? route.departure.volume : 0.),
                "invalid route volumes");
          if (route.reflections % 2)
            impulse += route.departure.volume;
        }
        Check(std::abs(impulse - dir.impulse_support.volume) <=
                  256 * std::numeric_limits<double>::epsilon() *
                      source.fluid.volume,
              "inconsistent impulse");
      }
      Check(active, "empty source");
    }
    Count(block.gradients, block.sources.size());
    for (auto& gradient : block.gradients) {
      Values(gradient.source_cell);
      amrex::IntVect const iv(gradient.source_cell);
      Check(box.contains(iv) && cells.erase(box.index(iv)) == 1,
            "invalid gradient source");
      Values(gradient.source_coefficient);
      Count(gradient.neighbors, 124);
      for (auto& neighbor : gradient.neighbors) {
        Values(neighbor.cell);
        Check(covered(neighbor.cell), "invalid gradient support");
        Values(neighbor.coefficient);
      }
    }
    Check(cells.empty(), "missing gradient");
    Match(m_digest);
    if constexpr (reading)
      Check(m_stream.empty(), "trailing data or read error");
    else if constexpr (!sizing)
      Check(m_stream.empty(), "record size mismatch");
  }
};
} // namespace lbm3d::case_io::detail
#endif
