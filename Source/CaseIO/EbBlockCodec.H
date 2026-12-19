#ifndef LBM3D_EB_BLOCK_CODEC_H_
#define LBM3D_EB_BLOCK_CODEC_H_

#include <EbPackage.H>
#include <fstream>
#include <set>
#include <stdexcept>
#include <type_traits>

namespace lbm3d::case_io::detail {

// Fixed-width scalars only. The magic also detects wrong byte order.
// The digest covers the header, all counts and all payload bytes.
template <class Stream> class EbBlockCodec {
  static constexpr bool reading = std::is_base_of_v<std::istream, Stream>;
  Stream& m_stream;
  std::uint64_t m_digest = 14695981039346656037ULL;

  static void Check(bool valid, char const* reason) {
    if (!valid)
      throw std::runtime_error(std::string("V23 EB2 block: ") + reason);
  }

  template <class T> void Scalar(T& value) {
    using Value = std::remove_const_t<T>;
    static_assert(sizeof(int) == 4 && sizeof(double) == 8);
    static_assert(std::is_same_v<Value, int> || std::is_same_v<Value, double> ||
                  std::is_same_v<Value, std::uint64_t>);
    if constexpr (reading)
      m_stream.read(reinterpret_cast<char*>(&value), sizeof(value));
    else
      m_stream.write(reinterpret_cast<char const*>(&value), sizeof(value));
    Check(m_stream.good(), "incomplete I/O");
    if constexpr (std::is_same_v<Value, double>)
      Check(std::isfinite(value), "non-finite value");
    auto const* bytes = reinterpret_cast<unsigned char const*>(&value);
    for (std::size_t i = 0; i < sizeof(value); ++i)
      m_digest = (m_digest ^ bytes[i]) * 1099511628211ULL;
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
    Count(block.boundaries, box.numPts());
    std::set<CellIndex> cells;
    for (auto& boundary : block.boundaries) {
      Values(boundary.cell);
      Check(box.contains(amrex::IntVect(boundary.cell)) &&
                cells.insert(boundary.cell).second,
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
    Count(block.sources, box.numPts());
    for (auto& source : block.sources) {
      Values(source.source);
      Check(box.contains(amrex::IntVect(source.source)) &&
                cells.insert(source.source).second,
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
                    boxes.contains(amrex::IntVect(route.target)),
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
      Check(cells.erase(gradient.source_cell) == 1, "invalid gradient source");
      Values(gradient.source_coefficient);
      Count(gradient.neighbors, 124);
      for (auto& neighbor : gradient.neighbors) {
        Values(neighbor.cell);
        Check(boxes.contains(amrex::IntVect(neighbor.cell)),
              "invalid gradient support");
        Values(neighbor.coefficient);
      }
    }
    Check(cells.empty(), "missing gradient");
    Match(m_digest);
    if constexpr (reading)
      Check(m_stream.peek() == std::char_traits<char>::eof() && m_stream.eof(),
            "trailing data or read error");
  }
};
} // namespace lbm3d::case_io::detail
#endif
