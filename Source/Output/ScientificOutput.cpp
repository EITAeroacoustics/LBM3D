#include <GridQuery.H>
#include "ScientificOutput.H"
#include <SurfelData.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <functional>
#include <map>
#include <set>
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

// Points, connectivity and cells have the same numbering collectives.
void NumberRows(MeshLayout& layout, Count vertices, Count indices,
                Count cells) {
  static_assert(sizeof(amrex::Long) == sizeof(Count));
  Count local[]{vertices, indices, cells}, offset[3]{};
  if (mpi::NProcs() == 1) {
    AMREX_ALWAYS_ASSERT(vertices > 0 && indices > 0 && cells > 0);
    layout = {{vertices, 0, vertices, vertices},
              {indices, 0, indices, indices},
              {cells, 0, cells, cells}};
    return;
  }
  BL_MPI_REQUIRE(
      MPI_Exscan(local, offset, 3, MPI_INT64_T, MPI_SUM, mpi::Communicator()));
  std::array<amrex::Long, 3> total{vertices, indices, cells};
  auto maximum = total;
  mpi::ReduceLongSum(total.data(), 3);
  mpi::ReduceLongMax(maximum.data(), 3);
  MeshRows* rows[]{&layout.points, &layout.connectivity, &layout.faces};
  for (int i = 0; i < 3; ++i) {
    if (mpi::MyProc() == 0)
      offset[i] = 0;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(total[i] > 0 && offset[i] >= 0 &&
                                         offset[i] <= total[i] - local[i],
                                     "Invalid scientific output dimensions.");
    *rows[i] = {local[i], offset[i], total[i], maximum[i]};
  }
}

using Key = std::array<double, 3>;
template <class K> struct Vertex {
  K key;
  Count block;
};

// Only candidate neighbours exchange keys. Reverse the same message order
// to return file IDs, including -1 for vertices not owned by the responder.
template <class T>
void Exchange(std::map<int, std::vector<T>> const& outgoing,
              std::map<int, std::vector<T>>& incoming) {
  static_assert(std::is_trivially_copyable_v<T>);
  constexpr std::size_t batch = 1 << 18;
  // Reserve before posting. Both maps stay alive and immutable in size
  // through completion, including on ranks with only one direction of traffic.
  std::size_t count = 0;
  for (auto const& entry : incoming)
    count += entry.second.size() / batch + (entry.second.size() % batch != 0);
  std::vector<mpi::Message> requests;
  requests.reserve(count);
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

class SharedPoints {
  struct Entry {
    // Minimum local block until ownership is settled, then the file ID.
    // Corner references bind to this same slot throughout both phases.
    Count slot;
    bool owned = true;
  };
  std::map<Key, Entry> m_entries;
  std::map<int, std::set<Key>> m_peers;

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
  Corner Add(Key key, Count block) {
    for (auto& x : key) {
      AMREX_ALWAYS_ASSERT(std::isfinite(x));
      if (x == 0)
        x = 0.;
    }
    auto& entry = m_entries.try_emplace(key, Entry{block}).first->second;
    entry.slot = std::min(entry.slot, block);
    return std::cref(entry.slot);
  }
  void Share(Key const& key, int peer) {
    if (peer != mpi::MyProc())
      m_peers[peer].insert(key);
  }
  template <class Pack, class Unpack>
  void Number(MeshLayout& layout, Count indices, Count cells, Pack pack,
              Unpack unpack) {
    if (mpi::NProcs() == 1) {
      NumberRows(layout, m_entries.size(), indices, cells);
      AssignIds(layout.points.offset);
      return;
    }
    using Query = Vertex<decltype(pack(Key{}))>;
    std::vector<Count> send(mpi::NProcs()), recv(send.size());
    std::map<int, std::vector<Query>> queries, incoming;
    std::map<int, std::vector<Count>> answers, returned;
    for (auto const& [peer, keys] : m_peers) {
      send[peer] = keys.size();
      queries[peer].reserve(keys.size());
      for (auto const& key : keys) {
        auto const& entry = m_entries.at(key);
        queries[peer].push_back({pack(key), entry.slot});
      }
    }
    m_peers.clear();
    BL_MPI_REQUIRE(MPI_Alltoall(send.data(), 1, MPI_INT64_T, recv.data(), 1,
                                MPI_INT64_T, mpi::Communicator()));
    for (int peer = 0; peer < mpi::NProcs(); ++peer)
      if (recv[peer])
        incoming[peer].resize(recv[peer]);
    Exchange(queries, incoming);
    // Only the packed keys survive request completion. Discard block IDs
    // peer by peer before building the reply buffers.
    std::map<int, std::vector<decltype(pack(Key{}))>> keys;
    for (auto& [peer, values] : queries) {
      auto& target = keys[peer];
      target.reserve(values.size());
      for (auto const& v : values)
        target.push_back(v.key);
      std::vector<Query>().swap(values);
    }
    queries.clear();
    for (auto const& [peer, values] : incoming)
      for (auto const& v : values) {
        auto it = m_entries.find(unpack(v.key));
        if (it == m_entries.end())
          continue;
        auto& entry = it->second;
        if (v.block < entry.slot)
          entry.owned = false;
      }
    Count count = 0;
    for (auto const& item : m_entries)
      count += item.second.owned;
    NumberRows(layout, count, indices, cells);
    AssignIds(layout.points.offset);
    for (auto& [peer, values] : incoming) {
      auto& reply = answers[peer];
      reply.reserve(values.size());
      for (auto const& v : values) {
        auto it = m_entries.find(unpack(v.key));
        reply.push_back(it == m_entries.end() ? -1 : it->second.slot);
      }
      std::vector<Query>().swap(values);
    }
    incoming.clear();
    for (auto const& [peer, values] : keys)
      returned[peer].resize(values.size());
    Exchange(answers, returned);
    for (auto const& [peer, values] : returned)
      for (std::size_t i = 0; i < values.size(); ++i)
        if (values[i] >= 0) {
          auto& entry = m_entries.at(unpack(keys.at(peer)[i]));
          AMREX_ALWAYS_ASSERT(!entry.owned && entry.slot == -1);
          entry.slot = values[i];
        }
  }
  static Count Id(Corner corner) {
    Count id = corner.get();
    AMREX_ALWAYS_ASSERT(id >= 0);
    return id;
  }
  Count Id(Key const& key) const {
    return Id(std::cref(m_entries.at(key).slot));
  }
  template <class F> void Owned(F f) const {
    for (auto const& [key, entry] : m_entries)
      if (entry.owned)
        f(key);
  }
};

void WritePlaneFields(MeshFile& file, MeshRows const& faces,
                      std::span<PlaneLevelView const> levels,
                      std::span<PlaneCell const> cells,
                      PlaneSamples const& samples) {
  GridFields const fields{};
  auto mask = [&](auto const& field, auto encode) {
    file.Field(field, faces, [&](auto emit) {
      for (auto const& cell : cells)
        encode(cell, emit);
    });
  };
  auto geometry = [&](auto const& field, auto encode) {
    file.Field(field, faces, [&](auto emit) {
      for (auto const& cell : cells)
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

void WritePlaneXdmf(std::string const& path, PlaneMeshView mesh,
                    PlaneSamples const& samples, MeshLayout& layout_plan,
                    int first_step, FieldBuffer<double>& encoding) {
  auto const& [levels, covered, cells, axis, index, time, step] = mesh;
  BL_PROFILE("LBM.WritePlaneXdmf");
  SharedPoints unique;
  std::vector<SharedPoints::Corner> corners;
  std::vector<std::uint8_t> split_edges;
  auto& [points, mixed, faces] = layout_plan;
  if (!faces.total) {
    BL_PROFILE("LBM.BuildPlaneTopology");
    AMREX_ALWAYS_ASSERT(!levels.empty() && levels.size() <= 31);
    auto const& fine = levels.back().geometry;
    int const offset = index - fine.Domain().smallEnd(axis);
    int const u = (axis + 1) % 3, v = (axis + 2) % 3;
    // Each coarse edge can have one 2:1 midpoint. Keep a byte per
    // face on refined meshes without requiring any particular cell order.
    std::size_t corner_count = 4 * cells.size();
    if (!covered.empty()) {
      split_edges.resize(cells.size());
      for (std::size_t i = 0; i < cells.size(); ++i) {
        auto const& cell = cells[i];
        if (cell.level >= int(covered.size()))
          continue;
        for (int edge = 0; edge < 4; ++edge) {
          auto adjacent = amrex::IntVect(cell.iv);
          adjacent[edge % 2 ? u : v] += (edge == 1 || edge == 2) ? 1 : -1;
          if (covered[cell.level].contains(adjacent)) {
            split_edges[i] |= 1u << edge;
            ++corner_count;
          }
        }
      }
    }
    corners.reserve(corner_count);
    for (std::size_t i = 0; i < cells.size(); ++i) {
      auto const& cell = cells[i];
      auto const split = split_edges.empty() ? 0 : split_edges[i];
      int lev = cell.level;
      auto const& domain = levels[lev].geometry.Domain();
      int const stride = 1 << (levels.size() - 1 - lev);
      Key lo{};
      for (int d : {u, v})
        lo[d] = Count(cell.iv[d] - domain.smallEnd(d)) * stride;
      // The normal coordinate identifies this slice. Tangential coordinates
      // are exact integer indices within the finest IntVect domain.
      lo[axis] = offset;
      auto add = [&](Key const& key) {
        corners.push_back(unique.Add(key, (Count(lev) << 32) + cell.block));
      };
      int edge = 0;
      for (int corner : {0, 1, 3, 2}) {
        auto key = lo;
        if (corner & 1)
          key[u] += stride;
        if (corner & 2)
          key[v] += stride;
        add(key);
        if (split & (1u << edge)) {
          key[edge % 2 ? v : u] += edge < 2 ? stride / 2 : -stride / 2;
          add(key);
        }
        ++edge;
      }
    }
    AMREX_ALWAYS_ASSERT(corners.size() == corner_count);
    // Query only the leaf cells touching a vertex, including diagonals.
    if (mpi::NProcs() > 1) {
      std::vector<std::pair<int, amrex::Box>> hits;
      unique.Owned([&](Key const& key) {
        for (int lev = 0; lev < int(levels.size()); ++lev) {
          auto const& grid = levels[lev];
          auto const& origin = grid.geometry.Domain().smallEnd();
          int stride = 1 << (levels.size() - 1 - lev);
          auto first = origin, last = origin;
          for (int d = 0; d < 3; ++d) {
            last[d] += int(key[d]) / stride;
            first[d] = last[d] - (d != axis && int(key[d]) % stride == 0);
          }
          amrex::Box nearby(first, last);
          if (lev < int(covered.size()) && covered[lev].contains(nearby))
            continue;
          hits.clear();
          grid.layout.intersections(nearby, hits);
          for (auto const& hit : hits)
            unique.Share(key, grid.mapping[hit.first]);
        }
      });
    }
    // The normal index is common to this slice. Tangential indices fit
    // IntVect, as required by the leaf lookup above (including 2:1 edges).
    using Index = std::array<int, 2>;
    unique.Number(
        layout_plan, corners.size() + 2 * cells.size(), cells.size(),
        [=](Key const& key) { return Index{int(key[u]), int(key[v])}; },
        [=](Index ij) {
          Key key{};
          key[axis] = offset;
          key[u] = ij[0];
          key[v] = ij[1];
          return key;
        });
  }
  MeshFile file(path, time, step, "Plane", first_step, encoding);
  file.Topology(mixed, faces.total, [&](auto emit) {
    Count start = 0;
    for (std::size_t face = 0; face < cells.size(); ++face) {
      Count n = 4;
      if (!split_edges.empty())
        n += std::popcount(split_edges[face]);
      emit(3);
      emit(n);
      for (Count i = 0; i < n; ++i)
        emit(unique.Id(corners[start++]));
    }
  });
  decltype(corners){}.swap(corners);
  decltype(split_edges){}.swap(split_edges);
  file.Points(points, [&](auto emit) {
    auto const& fine = levels.back().geometry;
    unique.Owned([&](Key const& key) {
      Key x{};
      // Keys are exact integer offsets from the finest domain origin.
      for (int d = 0; d < 3; ++d) {
        int const point = static_cast<int>(key[d]);
        x[d] = axis == d ? fine.CellCenter(point, d) : fine.LoEdge(point, d);
      }
      emit(x[0], x[1], x[2]);
    });
  });
  unique = {};
  WritePlaneFields(file, faces, levels, cells, samples);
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
  SharedPoints unique;
  auto& [points, mixed, faces] = layout_plan;
  if (!faces.total) {
    BL_PROFILE("LBM.BuildSurfaceTopology");
    Count length = 0, polygons = 0;
    grid::Hits hits;
    for (std::size_t i = 0; i < boxes.size(); ++i) {
      auto const& box = boxes[i];
      hits.clear();
      for (auto const& face : box.facets) {
        AMREX_ALWAYS_ASSERT(face.vertices.size() >= 3);
        auto cell = amrex::IntVect(face.surfel_cell);
        auto neighbours = amrex::grow(amrex::Box(cell, cell), 1);
        length += 2 + face.vertices.size();
        ++polygons;
        for (auto const& key : face.vertices)
          unique.Add(key, box.box_id);
        if (mpi::NProcs() > 1 && !layout[box.box_id].contains(neighbours)) {
          // A cell halo is a subset of its box halo. Query once per
          // boundary box, retaining the exact per-facet peer filter.
          if (hits.empty())
            grid::Neighbors(layout, box.box_id, 1, hits);
          for (auto const& hit : hits)
            if (hit.second.intersects(neighbours))
              for (auto const& key : face.vertices)
                unique.Share(key, mapping[hit.first]);
        }
      }
    }
    auto identity = [](Key key) { return key; };
    unique.Number(layout_plan, length, polygons, identity, identity);
  }
  AMREX_ALWAYS_ASSERT(densities.size() == std::size_t(faces.local));
  MeshFile file(path, mesh.time, mesh.coarse_step, "Surface", first_step);
  file.Topology(mixed, faces.total, [&](auto emit) {
    for (auto const& box : boxes)
      for (auto const& face : box.facets) {
        emit(3);
        emit(face.vertices.size());
        for (auto const& key : face.vertices)
          emit(unique.Id(key));
      }
  });
  file.Points(points, [&](auto emit) {
    unique.Owned([&](Key const& key) { emit(key[0], key[1], key[2]); });
  });
  unique = {};
  file.ScalarField(
      FieldDescriptor{"rho", H5T_NATIVE_DOUBLE, 1, FieldLifetime::PerFrame},
      faces, densities);
  file.Publish();
  amrex::Print() << "LBM_SURFEL_DENSITY path=" << path
                 << " sampling=fluid_side_affine_centroid\n";
}
} // namespace lbm3d
