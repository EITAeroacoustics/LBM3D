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
      throw std::runtime_error(std::string("V20 EB2 block: ") + reason);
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
    constexpr std::uint64_t standard = 0x4542325f56323001ULL,
                            guarded = 0x4542325f56323002ULL,
                            sampled = 0x4542325f56323005ULL;
    std::uint64_t magic = block.wall_sampling ? sampled
                          : block.wall_guard  ? guarded
                                              : standard;
    Scalar(magic);
    Check(magic == standard || magic == guarded || magic == sampled,
          "unsupported EB block schema");
    if constexpr (reading) {
      block.wall_guard = magic != standard;
      block.wall_sampling = magic == sampled;
    }
    Check(!block.wall_sampling || block.wall_guard,
          "sampling requires guarded transport");
    Match(level);
    Match(subdivisions);
    Match(int(block.box_id));
    for (int d = 0; d < 3; ++d) {
      Match(box.smallEnd(d));
      Match(box.bigEnd(d));
      Match(geometry.ProbLo(d));
      Match(geometry.CellSize(d));
    }
    if (block.wall_sampling) {
      auto const fine = amrex::refine(box, subdivisions);
      Count(block.stencils, fine.numPts());
      std::set<CellIndex> seen;
      for (auto& row : block.stencils) {
        Values(row.facet);
        Values(row.normal);
        Scalar(row.area);
        Scalar(row.distance);
        Scalar(row.tangent_shift);
        Check(row.tangent_shift >= 0 && row.tangent_shift <= 0.5,
              "invalid tangential offset");
        double norm = 0;
        for (double v : row.normal)
          norm += v * v;
        Check(fine.contains(amrex::IntVect(row.facet)) &&
                  seen.insert(row.facet).second && row.area > 0 &&
                  row.distance >= 1 && row.distance <= 2.5 &&
                  std::abs(norm - 1) < 1.e-10,
              "invalid wall sampling facet");
        Count(row.support, 8);
        double total = 0;
        auto const near =
            amrex::grow(amrex::coarsen(amrex::Box(amrex::IntVect(row.facet),
                                                  amrex::IntVect(row.facet)),
                                       subdivisions),
                        4);
        for (auto& entry : row.support) {
          Values(entry.cell);
          Scalar(entry.weight);
          Check(entry.weight >= 0 &&
                    near.contains(amrex::IntVect(entry.cell)) &&
                    boxes.contains(amrex::IntVect(entry.cell)),
                "invalid wall sample source");
          total += entry.weight;
        }
        Check(std::abs(total - 1) < 1.e-11,
              "wall sample weights do not sum to one");
      }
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
      if (!block.wall_guard) {
        Check(source.guards.empty(), "unexpected wall guard");
        continue;
      }
      Count(source.guards, 18);
      std::size_t next = 0;
      for (int q = 1; q < d3q19::ndir; ++q) {
        auto const& routes = source.directions[q].routes;
        if (std::none_of(routes.begin(), routes.end(), [](auto const& route) {
              return route.reflections > 0;
            }))
          continue;
        Check(next < source.guards.size(), "missing wall guard");
        auto& row = source.guards[next++];
        Scalar(row.q);
        Check(row.q == q, "invalid wall guard direction");
        Values(row.low);
        Values(row.high);
        for (int d = 0; d < 3; ++d) {
          double const width = geometry.CellSize(d) * (1. + 1.e-12);
          Check(-width <= row.low[d] && row.low[d] <= 0 && row.high[d] >= 0 &&
                    row.high[d] <= width,
                "invalid departure bound");
        }
        // At most n+1 intervals per corner along a line of n substeps.
        Count(row.contacts, 16ULL * subdivisions * subdivisions * subdivisions *
                                (2 * subdivisions + 1) * subdivisions);
        int depth = 0;
        constexpr int radix = EbWallGuard::radix;
        for (auto& code : row.contacts) {
          Scalar(code);
          Check(code > -radix * radix && code < radix * radix &&
                    code % radix != 0,
                "invalid wall contact");
          int const packed = std::abs(code);
          for (int id : {packed % radix, packed / radix}) {
            if (!id)
              continue;
            auto const offset = WallFacetOffset(id);
            for (int axis : offset)
              Check(axis >= -subdivisions && axis < 2 * subdivisions,
                    "wall contact outside halo");
          }
          Check(++depth <= subdivisions, "wall chain too long");
          if (code < 0)
            depth = 0;
        }
        Check(!row.contacts.empty() && depth == 0, "incomplete wall chain");
      }
      Check(next == source.guards.size(), "extra wall guards");
    }
    if (block.wall_guard) {
      Count(block.spin, block.sources.size());
      std::set<CellIndex> centers;
      for (auto const& source : block.sources)
        if (!source.guards.empty())
          centers.insert(source.source);
      for (auto& item : block.spin) {
        Values(item.center);
        Check(centers.erase(item.center) == 1, "invalid spin center");
        Count(item.deposits,
              36ULL * 27 * subdivisions * subdivisions * subdivisions);
        for (auto& dep : item.deposits) {
          Scalar(dep.q);
          Scalar(dep.code);
          Scalar(dep.volume);
          Scalar(dep.angular_norm);
          if (block.wall_sampling)
            Values(dep.offset);
          Check(dep.q > 0 && dep.q < 19 && dep.code != 0 &&
                    dep.code > -EbWallGuard::radix &&
                    dep.code < EbWallGuard::radix && dep.volume > 0 &&
                    dep.angular_norm >= 0,
                "invalid wall deposit");
        }
        Count(item.links, 19);
        bool self = false;
        for (auto& link : item.links) {
          Values(link.receiver);
          Scalar(link.volume);
          Scalar(link.norm);
          if (block.wall_sampling)
            for (auto& axis : link.transfer)
              Values(axis);
          Check(link.volume > 0 && link.norm >= 0 &&
                    boxes.contains(amrex::IntVect(link.receiver)),
                "invalid spin link");
          self |= link.receiver == item.center;
        }
        Check(self && !item.deposits.empty(), "missing spin support");
        if (block.wall_sampling) {
          std::set<std::pair<int, int>> keys;
          for (auto const& d : item.deposits)
            keys.emplace(d.q, d.code);
          Count(item.returns, keys.size() * keys.size());
          for (auto& pair : item.returns) {
            Scalar(pair.q);
            Scalar(pair.earlier);
            Scalar(pair.later);
            Scalar(pair.volume);
            Check(pair.volume > 0 && keys.count({pair.q, pair.earlier}) &&
                      keys.count({pair.q, pair.later}),
                  "invalid return coupling");
          }
        }
      }
      Check(centers.empty(), "incomplete spin plan");
      Count(block.wall_groups, amrex::grow(box, 1).numPts() * subdivisions *
                                   subdivisions * subdivisions);
      CellIndex previous{};
      bool first = true;
      for (auto& member : block.wall_groups) {
        Values(member.facet);
        Values(member.root);
        Check((first || previous < member.facet) &&
                  member.root < member.facet &&
                  amrex::grow(box, 1).contains(amrex::coarsen(
                      amrex::IntVect(member.facet), subdivisions)) &&
                  boxes.contains(amrex::coarsen(amrex::IntVect(member.root),
                                                subdivisions)),
              "invalid wall group");
        previous = member.facet;
        first = false;
      }
    }
    if (block.wall_sampling) {
      Count(block.responses, block.stencils.size());
      std::set<CellIndex> roots, members;
      for (auto const& stencil : block.stencils)
        roots.insert(stencil.facet);
      for (auto& group : block.responses) {
        Count(group.members, WallResponse::max_members);
        Check(!group.members.empty(), "empty wall response");
        CellIndex previous{};
        bool first = true;
        for (auto& row : group.members) {
          Values(row.facet);
          Check((first ? roots.erase(row.facet) == 1 : previous < row.facet) &&
                    members.insert(row.facet).second &&
                    boxes.contains(amrex::coarsen(amrex::IntVect(row.facet),
                                                  subdivisions)),
                "invalid response group member");
          first = false;
          previous = row.facet;
          Count(row.columns, 18);
          int last = 0;
          for (auto& column : row.columns) {
            Scalar(column.q);
            Check(column.q > last && column.q <= 18,
                  "invalid response direction");
            last = column.q;
            Values(column.projection);
          }
          Check(row.columns.size() >= 3,
                "insufficient wall response directions");
        }
        auto const size = 3 * group.members.size();
        Count(group.inverse, size * size);
        Check(group.inverse.size() == size * size ||
                  (group.members.size() == 1 && group.inverse.empty()),
              "invalid wall response inverse");
        Values(group.inverse);
      }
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
