#include <GridQuery.H>
#include <ArrayCapacity.H>
#include <CollectiveCallback.H>
#include <ArchiveCollectives.H>
#include <PeerLayout.H>
#include <stdexcept>
#include "ScientificOutput.H"
#include <SurfelData.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <span>
#include <cmath>
#include <type_traits>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_BLProfiler.H>
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include "MeshFile.H"

namespace lbm3d {
namespace mpi = amrex::ParallelDescriptor;

void PublishSeries(std::string const& path) {
  int failed = mpi::IOProcessor() && !ScientificFile::FinishSeries(path);
  mpi::ReduceIntMax(failed);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!failed,
                                   "Cannot publish XDMF time series: " + path);
}

namespace {
using Count = std::int64_t;

void CheckMeshCapacity(bool failed) {
  int const rank = case_io::FirstFailure(failed);
  if (rank != mpi::NProcs())
    throw std::overflow_error("Scientific mesh capacity exceeded on rank " +
                              std::to_string(rank));
}

template <class Corners>
Count ReserveCorners(Corners& corners, std::size_t n, std::size_t cells) {
  auto const mixed = ArrayCapacity::Sum(n, ArrayCapacity::Bytes(cells, 2));
  bool failed =
      ArrayCapacity::Bytes(n, sizeof(*corners.data())) > ArrayCapacity::limit ||
      mixed > ArrayCapacity::limit;
  if (!failed) {
    try {
      corners.reserve(n, amrex::GrowthStrategy::Exact);
    } catch (std::bad_alloc const&) {
      failed = true;
    }
  }
  CheckMeshCapacity(failed);
  return static_cast<Count>(mixed);
}

// Validate the exact global dimensions before the signed prefix scan.
// Each 32-bit column fits a Long for up to INT_MAX participants. A
// negative local count also forces the high word out of range.
template <int N>
std::array<MeshRows, N> NumberRanges(std::array<Count, N> const& local) {
  static_assert(N == 1 || N == 3);
  static_assert(sizeof(amrex::Long) == sizeof(Count));
  std::array<Count, N> offset{}, total{};
  std::array<amrex::Long, N> maximum;
  std::array<amrex::Long, 2 * N> words;
  constexpr auto mask = 0xffffffffULL;
  for (int i = 0; i < N; ++i) {
    auto n = static_cast<std::uint64_t>(local[i]);
    words[2 * i] = n >> 32;
    words[2 * i + 1] = n & mask;
    maximum[i] = local[i];
  }
  if (mpi::NProcs() > 1)
    mpi::ReduceLongSum(words.data(), 2 * N);
  for (int i = 0; i < N; ++i) {
    auto high = words[2 * i] + (words[2 * i + 1] >> 32);
    if (high > (std::numeric_limits<Count>::max() >> 32))
      throw std::overflow_error("Scientific mesh row count overflow");
    total[i] = (high << 32) | (words[2 * i + 1] & mask);
    // Vertex rows store three doubles. Connectivity uses one int64 per row.
    auto const width = i == 0 ? 24 : 8;
    if (total[i] > std::numeric_limits<MPI_Offset>::max() / width)
      throw std::overflow_error(
          "Scientific mesh dataset exceeds file offset range");
  }
  if (mpi::NProcs() > 1) {
    // Only one small rank table resides on the I/O rank. Use the same
    // checked prefix order as CaseIO, also for empty partitions.
    offset = case_io::RankOffsets(local, total.data());
    mpi::ReduceLongMax(maximum.data(), N);
  }
  std::array<MeshRows, N> rows;
  for (int i = 0; i < N; ++i) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(total[i] > 0 && offset[i] >= 0 &&
                                         offset[i] <= total[i] - local[i],
                                     "Invalid scientific output dimensions.");
    rows[i] = {local[i], offset[i], total[i], maximum[i]};
  }
  return rows;
}

void NumberRows(MeshLayout& layout, Count vertices, Count indices,
                Count cells) {
  auto const [points, connectivity, faces] =
      NumberRanges<3>({vertices, indices, cells});
  layout = {points, connectivity, faces};
}

using XYZ = std::array<double, 3>;
template <class K> struct Vertex {
  K key;
  Count block;
};

// Packet lengths are known before posting. Allocate exactly once and
// keep the ordered map only for routing nonempty peers.
template <class T> using Packets = std::map<int, case_io::HostBuffer<T>>;
template <class T> auto& Packet(Packets<T>& packets, int peer, std::size_t n) {
  auto& data =
      packets.try_emplace(peer, case_io::HostStorage<T>()).first->second;
  data.reserve(n, amrex::GrowthStrategy::Exact);
  return data;
}

// Only candidate neighbours exchange keys. Reverse the same message order
// to return file IDs, including -1 for vertices not owned by the responder.
template <class T, class Prepare>
void Exchange(Packets<T> const& outgoing, Packets<T>& incoming,
              char const* phase, int step, Prepare const& prepare) {
  static_assert(std::is_trivially_copyable_v<T>);
  constexpr std::size_t batch = 1 << 18;
  // Reserve before posting. Both maps stay alive and immutable in size
  // through completion, including on ranks with only one direction of traffic.
  static_assert(batch <= std::numeric_limits<int>::max() / sizeof(T));
  std::vector<mpi::Message> requests;
  detail::CollectiveCallback(mpi::Communicator(), phase, step, [&] {
    prepare();
    std::size_t count = 0;
    for (auto const& entry : incoming)
      count += entry.second.size() / batch + (entry.second.size() % batch != 0);
    requests.reserve(count);
  });
  int const tag = mpi::SeqNum();
  for (auto& [peer, values] : incoming)
    for (std::size_t i = 0; i < values.size(); i += batch) {
      auto n = std::min(batch, values.size() - i);
      requests.push_back(mpi::Arecv(reinterpret_cast<char*>(values.data() + i),
                                    n * sizeof(T), peer, tag));
    }
  for (auto const& [peer, values] : outgoing)
    for (std::size_t i = 0; i < values.size(); i += batch) {
      auto n = std::min(batch, values.size() - i);
      mpi::Send(reinterpret_cast<char const*>(values.data() + i), n * sizeof(T),
                peer, tag);
    }
  for (auto& request : requests)
    request.wait();
}

// Pointers in the AMReX packets must name a type visible to CUDA's
// generated code. Keep it local to this translation unit.
struct PointEntry {
  // Minimum local block until ownership is settled, then the file ID.
  Count slot;
  bool owned = true;
  bool interior = false;
};

template <class Key> class SharedPoints {
  using Entry = PointEntry;
  using Nodes = std::map<Key, Entry>;
  using Node = typename Nodes::value_type;
  // Map nodes are stable through numbering. Only the immutable coordinate
  // determines wire order, even when a later facet lowers the owning block.
  struct ByKey {
    bool operator()(Node const* a, Node const* b) const {
      return a->first < b->first;
    }
  };
  Nodes m_entries;
  std::map<int, std::set<Node*, ByKey>> m_peers;

  void Share(Node& node, int peer) {
    if (peer != mpi::MyProc())
      m_peers[peer].insert(&node);
  }

  void AssignIds(Count next) {
    // No block comparisons remain. Remote IDs stay unresolved until the
    // reverse exchange, so only the owner can return a nonnegative ID.
    for (auto& [key, entry] : m_entries)
      entry.slot = entry.owned ? next++ : -1;
  }

public:
  // Map insertions preserve references. Number fills the slots in place,
  // including remote IDs, before topology emission releases the corners.
  using Corner = std::reference_wrapper<Count const>;
  Corner Add(Key key, Count block, bool interior = false,
             std::span<int const> peers = {}) {
    if constexpr (std::is_same_v<Key, XYZ>) {
      for (auto& x : key) {
        AMREX_ALWAYS_ASSERT(std::isfinite(x));
        if (x == 0)
          x = 0.;
      }
    }
    auto& node = *m_entries.try_emplace(key, Entry{block}).first;
    auto& entry = node.second;
    entry.slot = std::min(entry.slot, block);
    entry.interior = entry.interior || interior;
    for (int peer : peers)
      Share(node, peer);
    return std::cref(entry.slot);
  }
  template <class Collect>
  void Number(MeshLayout& layout, Count indices, Count cells, int step,
              Collect const& collect) {
    peer_layout::CountBlocks<Count> counts;
    auto build = [&] {
      collect();
      if (mpi::NProcs() > 1) {
        counts.Prepare();
        for (int peer = 0; peer < mpi::NProcs(); ++peer) {
          auto it = m_peers.find(peer);
          Count const n = it == m_peers.end() ? 0 : it->second.size();
          counts.Set(peer, &n);
        }
      }
    };
    detail::CollectiveCallback(mpi::Communicator(), "mesh vertices", step,
                               build);
    if (mpi::NProcs() == 1) {
      NumberRows(layout, m_entries.size(), indices, cells);
      AssignIds(layout.points.offset);
      return;
    }
    using Query = Vertex<Key>;
    Packets<Query> queries, incoming;
    Packets<Count> answers, returned;
    // Local bindings follow wire order. Only keys and block IDs cross ranks.
    Packets<Entry*> destinations;
    counts.Exchange();
    // Both directions coexist. Query is larger than the returned ID
    // and the pointer to its stable local binding.
    std::size_t bytes = 0;
    auto charge = [&](std::size_t n) {
      bytes = ArrayCapacity::Sum(
          bytes, ArrayCapacity::Bytes(n, sizeof(Query) + sizeof(Entry*)));
    };
    for (auto const& [peer, nodes] : m_peers)
      charge(nodes.size());
    for (int peer = 0; peer < mpi::NProcs(); ++peer) {
      Count n;
      counts.Get(peer, &n);
      charge(n);
    }
    CheckMeshCapacity(bytes > ArrayCapacity::limit);
    auto prepare_queries = [&] {
      for (auto& [peer, nodes] : m_peers) {
        auto& outgoing = Packet(queries, peer, nodes.size());
        auto& targets = Packet(destinations, peer, nodes.size());
        for (auto* node : nodes) {
          outgoing.push_back({node->first, node->second.slot});
          targets.push_back(&node->second);
        }
        nodes.clear();
      }
      m_peers.clear();
      for (int peer = 0; peer < mpi::NProcs(); ++peer) {
        Count n;
        counts.Get(peer, &n);
        if (n)
          Packet(incoming, peer, n).resize(n, amrex::GrowthStrategy::Exact);
      }
    };
    Exchange(queries, incoming, "mesh queries", step, prepare_queries);
    queries.clear();
    // Resolve each incoming key once. AssignIds updates the same nodes
    // after all peers have contributed to the ownership decision.
    Packets<Entry const*> sources;
    auto match = [&] {
      for (auto& [peer, values] : incoming) {
        auto& matches = Packet(sources, peer, values.size());
        for (auto const& v : values) {
          auto it = m_entries.find(v.key);
          auto* entry = it == m_entries.end() ? nullptr : &it->second;
          if (entry && v.block < entry->slot)
            entry->owned = false;
          matches.push_back(entry);
        }
        values = case_io::HostStorage<Query>();
      }
      incoming.clear();
    };
    detail::CollectiveCallback(mpi::Communicator(), "mesh matches", step,
                               match);
    Count count = 0;
    for (auto const& item : m_entries)
      count += item.second.owned;
    MeshLayout numbered;
    NumberRows(numbered, count, indices, cells);
    AssignIds(numbered.points.offset);
    auto prepare_answers = [&] {
      for (auto& [peer, matches] : sources) {
        auto& reply = Packet(answers, peer, matches.size());
        for (auto const* entry : matches)
          reply.push_back(entry ? entry->slot : -1);
        matches = case_io::HostStorage<Entry const*>();
      }
      sources.clear();
      for (auto const& [peer, targets] : destinations)
        Packet(returned, peer, targets.size())
            .resize(targets.size(), amrex::GrowthStrategy::Exact);
    };
    Exchange(answers, returned, "mesh replies", step, prepare_answers);
    for (auto const& [peer, values] : returned) {
      auto const& targets = destinations.at(peer);
      for (std::size_t i = 0; i < values.size(); ++i)
        if (values[i] >= 0) {
          auto& entry = *targets[i];
          AMREX_ALWAYS_ASSERT(!entry.owned && entry.slot == -1);
          entry.slot = values[i];
        }
    }
    layout = numbered;
  }
  static Count Id(Corner corner) {
    Count id = corner.get();
    AMREX_ALWAYS_ASSERT(id >= 0);
    return id;
  }
  template <class F> void BoundaryCandidates(F f) {
    for (auto& node : m_entries)
      if (!node.second.interior)
        f(node.first, node.second.slot, [&](int peer) { Share(node, peer); });
  }
  template <class F> void Owned(F f) const {
    for (auto const& [key, entry] : m_entries)
      if (entry.owned)
        f(key);
  }
};

void WritePlaneFields(MeshFile& file, MeshRows const& faces,
                      std::span<PlaneLevelView const> levels,
                      PlaneRows const& rows, PlaneSamples const& samples) {
  GridFields const fields{};
  auto mask = [&](auto const& field, auto encode) {
    file.Field(field, faces, [&](auto emit) {
      for (auto const& cell : rows.value())
        encode(cell, emit);
    });
  };
  auto geometry = [&](auto const& field, auto encode) {
    file.Field(field, faces, [&](auto emit) {
      for (auto const& cell : rows.value())
        encode(cell.level, levels[cell.level].geometry, emit);
    });
  };
  mask(fields.fraction, GridFields::Fraction);
  mask(fields.kind, GridFields::Kind);
  mask(fields.valid, GridFields::Valid);
  file.MomentFields(fields, faces, samples);
  geometry(fields.level, GridFields::Level);
  geometry(fields.width, GridFields::Width);
}

} // namespace

MeshRows NumberMeshRows(std::int64_t local) {
  return NumberRanges<1>({local})[0];
}

void WritePlaneXdmf(std::string const& path, PlaneMeshView mesh,
                    PlaneSamples const& samples, MeshLayout& layout_plan,
                    int first_step, FieldBuffer<double>& encoding) {
  auto const& [levels, covered, rows, axis, index, time, step] = mesh;
  BL_PROFILE("LBM.WritePlaneXdmf");
  // Drop the constant normal in XYZ order so numbering stays identical
  // even for a Y-normal plane whose corners wind in Z, X order.
  using Index = std::array<int, 2>;
  SharedPoints<Index> unique;
  auto corners = case_io::HostStorage<SharedPoints<Index>::Corner>();
  int const u = (axis + 1) % 3, v = (axis + 2) % 3;
  int const iu = u > v, iv = 1 - iu;
  int normal = 0;
  auto offsets = [&](Index key) {
    std::array<int, 3> xyz{};
    xyz[axis] = normal;
    xyz[u] = key[iu];
    xyz[v] = key[iv];
    return xyz;
  };
  auto& [points, mixed, faces] = layout_plan;
  std::size_t corner_count = 0;
  auto collect = [&] {
    auto const& cells = rows.value();
    for (auto const& cell : cells) {
      int lev = cell.level;
      auto const& domain = levels[lev].geometry.Domain();
      int const stride = 1 << (levels.size() - 1 - lev);
      auto lower = [&](int d) {
        Count const lo = (Count(cell.iv[d]) - domain.smallEnd(d)) * stride;
        AMREX_ALWAYS_ASSERT(lo >= 0 &&
                            lo + stride <= std::numeric_limits<int>::max());
        return int(lo);
      };
      Index lo{};
      lo[iu] = lower(u);
      lo[iv] = lower(v);
      Count const block = (Count(lev) << 32) + cell.block;
      int edge = 0;
      for (int corner : {0, 1, 3, 2}) {
        auto key = lo;
        if (corner & 1)
          key[iu] += stride;
        if (corner & 2)
          key[iv] += stride;
        corners.push_back(
            unique.Add(key, block, corner == 0 && cell.interior_low_corner));
        if (cell.split_edges & (1u << edge)) {
          key[edge % 2 ? iv : iu] += edge < 2 ? stride / 2 : -stride / 2;
          corners.push_back(unique.Add(key, block));
        }
        ++edge;
      }
    }
    AMREX_ALWAYS_ASSERT(corners.size() == corner_count);
    if (mpi::NProcs() > 1) {
      // The vertex dictionary visits keys in lexicographic order. Keep
      // one strip per level and layout along the fast tangential axis.
      // Bound the lookahead by one source block even on finer levels.
      struct Strip {
        amrex::Box region;
        grid::Hits hits;
      };
      std::vector<Strip> strips(levels.size()), coverage(covered.size());
      int const along = std::max(u, v);
      unique.BoundaryCandidates([&](Index ij, Count block, auto share) {
        auto const key = offsets(ij);
        auto const& source = levels[block >> 32].layout;
        int const width =
            source[static_cast<std::uint32_t>(block)].length(along);
        for (int lev = 0; lev < int(levels.size()); ++lev) {
          auto const& layer = levels[lev];
          auto const& origin = layer.geometry.Domain().smallEnd();
          int stride = 1 << (levels.size() - 1 - lev);
          auto first = origin, last = origin;
          for (int d = 0; d < 3; ++d) {
            last[d] += key[d] / stride;
            first[d] = last[d] - (d != axis && key[d] % stride == 0);
          }
          amrex::Box nearby(first, last);
          // Each strip advances independently. Fully hidden vertices
          // need no layout search and cannot evict useful layout hits.
          auto lookup = [&](Strip& strip,
                            amrex::BoxArray const& boxes) -> grid::Hits const& {
            if (!strip.region.contains(nearby)) {
              strip.region = nearby;
              auto const high = layer.geometry.Domain().bigEnd(along);
              if (last[along] < high)
                strip.region.setBig(
                    along,
                    int(std::min<Count>(high, Count(last[along]) + width)));
              grid::Intersections(boxes, strip.region, strip.hits);
            }
            return strip.hits;
          };
          if (lev < int(covered.size())) {
            // Aligned 2:1 child boxes are disjoint in parent coordinates.
            // Keep the native query for heavily fragmented strips.
            auto const& hits = lookup(coverage[lev], covered[lev]);
            if (hits.size() > 16) {
              if (covered[lev].contains(nearby))
                continue;
            } else {
              auto remaining = nearby.numPts();
              for (auto const& hit : hits) {
                auto const part = hit.second & nearby;
                if (part.ok())
                  remaining -= part.numPts();
              }
              if (!remaining)
                continue;
            }
          }
          // Preserve the exact incident cells including diagonal neighbours.
          for (auto const& hit : lookup(strips[lev], layer.layout))
            if (hit.second.intersects(nearby))
              share(layer.mapping[hit.first]);
        }
      });
    }
  };
  if (!faces.total) {
    BL_PROFILE("LBM.BuildPlaneTopology");
    auto const& cells = rows.value();
    AMREX_ALWAYS_ASSERT(!levels.empty() && levels.size() <= 31);
    normal = index - levels.back().geometry.Domain().smallEnd(axis);
    corner_count = ArrayCapacity::Bytes(cells.size(), 4);
    if (!covered.empty())
      for (auto const& cell : cells)
        corner_count =
            ArrayCapacity::Sum(corner_count, std::popcount(cell.split_edges));
    auto const indices = ReserveCorners(corners, corner_count, cells.size());
    unique.Number(layout_plan, indices, cells.size(), step, collect);
  }
  MeshFile file(path, time, step, "Plane", first_step, encoding);
  file.Topology(mixed, faces.total, [&](auto emit) {
    Count start = 0;
    for (auto const& cell : rows.value()) {
      Count const n = 4 + std::popcount(cell.split_edges);
      emit(3);
      emit(n);
      for (Count i = 0; i < n; ++i)
        emit(unique.Id(corners[start++]));
    }
  });
  corners = case_io::HostStorage<typename decltype(corners)::value_type>();
  file.Points(points, [&](auto emit) {
    auto const& fine = levels.back().geometry;
    unique.Owned([&](Index ij) {
      auto const key = offsets(ij);
      XYZ x{};
      // Keys are exact integer offsets from the finest domain origin.
      for (int d = 0; d < 3; ++d) {
        int const point = key[d];
        x[d] = axis == d ? fine.CellCenter(point, d) : fine.LoEdge(point, d);
      }
      emit(x[0], x[1], x[2]);
    });
  });
  unique = {};
  WritePlaneFields(file, faces, levels, rows, samples);
  file.Publish();
  amrex::Print() << "LBM_SAMPLE_PLANE path=" << path << " axis=" << axis
                 << " cells=" << faces.total << '\n';
}

void WriteSurfaceXdmf(std::string const& path, SurfaceMeshView mesh,
                      std::vector<SurfelBoxData> const& boxes,
                      std::span<double const> densities,
                      MeshLayout& layout_plan, int first_step) {
  BL_PROFILE("LBM.WriteSurfaceXdmf");
  auto const& layout = mesh.layout;
  auto const& mapping = mesh.mapping;
  SharedPoints<XYZ> unique;
  auto corners = case_io::HostStorage<SharedPoints<XYZ>::Corner>();
  auto& [points, mixed, faces] = layout_plan;
  auto collect = [&] {
    grid::Hits hits;
    std::vector<int> peers;
    for (std::size_t i = 0; i < boxes.size(); ++i) {
      auto const& box = boxes[i];
      hits.clear();
      for (auto const& face : box.facets) {
        AMREX_ALWAYS_ASSERT(face.vertices.size() >= 3);
        auto cell = amrex::IntVect(face.surfel_cell);
        auto neighbours = amrex::grow(amrex::Box(cell, cell), 1);
        peers.clear();
        if (mpi::NProcs() > 1 && !layout[box.box_id].contains(neighbours)) {
          // A cell halo is a subset of its box halo. Query once per
          // boundary box, retaining the exact per-facet peer filter.
          if (hits.empty())
            grid::Neighbors(layout, box.box_id, 1, hits);
          for (auto const& hit : hits)
            if (hit.second.intersects(neighbours))
              peers.push_back(mapping[hit.first]);
        }
        for (auto const& key : face.vertices)
          corners.push_back(unique.Add(key, box.box_id, false, peers));
      }
    }
  };
  if (!faces.total) {
    BL_PROFILE("LBM.BuildSurfaceTopology");
    // Store one slot reference per vertex occurrence for the first frame only.
    std::size_t corner_count = 0;
    std::size_t polygons = 0;
    for (auto const& box : boxes) {
      polygons = ArrayCapacity::Sum(polygons, box.facets.size());
      for (auto const& face : box.facets)
        corner_count = ArrayCapacity::Sum(corner_count, face.vertices.size());
    }
    auto const indices = ReserveCorners(corners, corner_count, polygons);
    unique.Number(layout_plan, indices, polygons, mesh.coarse_step, collect);
  }
  AMREX_ALWAYS_ASSERT(densities.size() == std::size_t(faces.local));
  MeshFile file(path, mesh.time, mesh.coarse_step, "Surface", first_step);
  file.Topology(mixed, faces.total, [&](auto emit) {
    std::size_t start = 0;
    for (auto const& box : boxes)
      for (auto const& face : box.facets) {
        emit(3);
        emit(face.vertices.size());
        for (std::size_t i = 0; i < face.vertices.size(); ++i)
          emit(unique.Id(corners[start++]));
      }
  });
  corners = case_io::HostStorage<typename decltype(corners)::value_type>();
  file.Points(points, [&](auto emit) {
    unique.Owned([&](XYZ const& key) { emit(key[0], key[1], key[2]); });
  });
  unique = {};
  file.ScalarField(FieldDescriptor{"rho", series::Scalar::Float64, 1,
                                   FieldLifetime::PerFrame},
                   faces, densities);
  file.Publish();
  amrex::Print() << "LBM_SURFEL_DENSITY path=" << path
                 << " sampling=fluid_side_affine_centroid\n";
}
} // namespace lbm3d
