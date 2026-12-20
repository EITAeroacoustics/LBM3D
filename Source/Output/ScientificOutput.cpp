#include "ScientificOutput.H"
#include <SurfelData.H>
#include <LBM3D.H>
#include <map>
#include <set>
#include <cmath>
#include <type_traits>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_BLProfiler.H>
#include <algorithm>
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

MeshRows NumberRows(Count size) {
  MeshRows rows;
  auto& [local, offset, total, maximum] = rows;
  local = size;
  BL_MPI_REQUIRE(MPI_Exscan(&local, &offset, 1, MPI_INT64_T, MPI_SUM,
                            mpi::Communicator()));
  if (mpi::MyProc() == 0)
    offset = 0;
  BL_MPI_REQUIRE(MPI_Allreduce(&local, &total, 1, MPI_INT64_T, MPI_SUM,
                               mpi::Communicator()));
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(total > 0 && offset >= 0 &&
                                       offset <= total - local,
                                   "Invalid scientific output dimensions.");
  BL_MPI_REQUIRE(MPI_Allreduce(&local, &maximum, 1, MPI_INT64_T, MPI_MAX,
                               mpi::Communicator()));
  return rows;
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
    Count block, id = -1;
    bool owned = true;
  };
  std::map<Key, Entry> m_entries;
  std::map<int, std::set<Key>> m_peers;

public:
  void Add(Key key, Count block) {
    for (auto& x : key) {
      AMREX_ALWAYS_ASSERT(std::isfinite(x));
      if (x == 0)
        x = 0.;
    }
    auto& entry = m_entries.try_emplace(key, Entry{block}).first->second;
    entry.block = std::min(entry.block, block);
  }
  void Share(Key const& key, int peer) {
    if (peer != mpi::MyProc())
      m_peers[peer].insert(key);
  }
  template <class Pack, class Unpack>
  MeshRows Number(Pack pack, Unpack unpack) {
    using Query = Vertex<decltype(pack(Key{}))>;
    std::vector<Count> send(mpi::NProcs()), recv(send.size());
    std::map<int, std::vector<Query>> queries, incoming;
    std::map<int, std::vector<Count>> answers, returned;
    for (auto const& [peer, keys] : m_peers) {
      send[peer] = keys.size();
      queries[peer].reserve(keys.size());
      for (auto const& key : keys) {
        auto const& entry = m_entries.at(key);
        queries[peer].push_back({pack(key), entry.block});
      }
    }
    m_peers.clear();
    BL_MPI_REQUIRE(MPI_Alltoall(send.data(), 1, MPI_INT64_T, recv.data(), 1,
                                MPI_INT64_T, mpi::Communicator()));
    for (int peer = 0; peer < mpi::NProcs(); ++peer)
      if (recv[peer])
        incoming[peer].resize(recv[peer]);
    Exchange(queries, incoming);
    for (auto const& [peer, values] : incoming)
      for (auto const& v : values) {
        auto it = m_entries.find(unpack(v.key));
        if (it == m_entries.end())
          continue;
        auto& entry = it->second;
        if (v.block < entry.block)
          entry.owned = false;
      }
    Count count = 0;
    for (auto const& item : m_entries)
      count += item.second.owned;
    auto rows = NumberRows(count);
    Count next = rows.offset;
    for (auto& item : m_entries)
      if (item.second.owned)
        item.second.id = next++;
    for (auto const& [peer, values] : incoming) {
      auto& reply = answers[peer];
      reply.reserve(values.size());
      for (auto const& v : values) {
        auto it = m_entries.find(unpack(v.key));
        reply.push_back(it == m_entries.end() ? -1 : it->second.id);
      }
    }
    incoming.clear();
    for (auto const& [peer, values] : queries)
      returned[peer].resize(values.size());
    Exchange(answers, returned);
    for (auto const& [peer, values] : returned)
      for (std::size_t i = 0; i < values.size(); ++i)
        if (values[i] >= 0) {
          auto& entry = m_entries.at(unpack(queries.at(peer)[i].key));
          AMREX_ALWAYS_ASSERT(entry.id < 0);
          entry.id = values[i];
        }
    return rows;
  }
  Count Id(Key const& key) const {
    Count id = m_entries.at(key).id;
    AMREX_ALWAYS_ASSERT(id >= 0);
    return id;
  }
  template <class F> void Owned(F f) const {
    for (auto const& [key, entry] : m_entries)
      if (entry.owned)
        f(key);
  }
};

} // namespace

void WritePlaneXdmf(std::string const& path,
                    std::vector<LBM3D const*> const& levels,
                    std::vector<amrex::BoxArray> const& covered, int axis,
                    int index, std::vector<PlaneCell> const& cells,
                    MeshLayout& layout_plan, int first_step) {
  BL_PROFILE("LBM.WritePlaneXdmf");
  auto const& fine = levels.back()->DomainGeometry();
  int const offset = index - fine.Domain().smallEnd(axis);
  int const u = (axis + 1) % 3, v = (axis + 2) % 3;
  SharedPoints unique;
  std::vector<Key> corners;
  std::vector<Count> ends;
  AMREX_ALWAYS_ASSERT(levels.size() <= 31);
  auto& [points, mixed, faces] = layout_plan;
  if (!faces.total) {
    BL_PROFILE("LBM.BuildPlaneTopology");
    for (auto const& cell : cells) {
      int lev = cell.level;
      auto const& domain = levels[lev]->DomainGeometry().Domain();
      int const stride = 1 << (levels.size() - 1 - lev);
      Key lo{};
      for (int d : {u, v})
        lo[d] = Count(cell.iv[d] - domain.smallEnd(d)) * stride;
      // The normal coordinate identifies this slice. Tangential coordinates
      // are exact integer indices within the finest IntVect domain.
      lo[axis] = offset;
      auto add = [&](Key const& key) {
        unique.Add(key, (Count(lev) << 32) + cell.block);
        corners.push_back(key);
      };
      int edge = 0;
      for (int corner : {0, 1, 3, 2}) {
        auto key = lo;
        if (corner & 1)
          key[u] += stride;
        if (corner & 2)
          key[v] += stride;
        add(key);
        if (lev < int(covered.size())) {
          auto adjacent = amrex::IntVect(cell.iv);
          adjacent[edge % 2 ? u : v] += (edge == 1 || edge == 2) ? 1 : -1;
          // With nested 2:1 patches a coarse edge abuts at most two
          // children. EB2 cut cells are strictly inside the finest patch.
          if (covered[lev].contains(adjacent)) {
            key[edge % 2 ? v : u] += edge < 2 ? stride / 2 : -stride / 2;
            add(key);
          }
        }
        ++edge;
      }
      ends.push_back(corners.size());
    }
    // Query only the leaf cells touching a vertex, including diagonals.
    unique.Owned([&](Key const& key) {
      for (int lev = 0; lev < int(levels.size()); ++lev) {
        auto const& solver = *levels[lev];
        auto const& state = solver.DistributionState();
        auto const& origin = solver.DomainGeometry().Domain().smallEnd();
        int stride = 1 << (levels.size() - 1 - lev);
        auto first = origin, last = origin;
        for (int d = 0; d < 3; ++d) {
          last[d] += int(key[d]) / stride;
          first[d] = last[d] - (d != axis && int(key[d]) % stride == 0);
        }
        amrex::Box nearby(first, last);
        if (lev < int(covered.size()) && covered[lev].contains(nearby))
          continue;
        for (auto const& hit : state.boxArray().intersections(nearby))
          unique.Share(key, state.DistributionMap()[hit.first]);
      }
    });
    faces = NumberRows(cells.size());
    mixed = NumberRows(corners.size() + 2 * ends.size());
    // The normal index is common to this slice. Tangential indices fit
    // IntVect, as required by the leaf lookup above (including 2:1 edges).
    using Index = std::array<int, 2>;
    points = unique.Number(
        [=](Key const& key) { return Index{int(key[u]), int(key[v])}; },
        [=](Index ij) {
          Key key{};
          key[axis] = offset;
          key[u] = ij[0];
          key[v] = ij[1];
          return key;
        });
  }
  AMREX_ALWAYS_ASSERT(faces.local == static_cast<Count>(cells.size()));
  MeshFile file(path, levels.front()->Time(), levels.front()->Step(), "Plane",
                first_step);
  file.Topology(mixed, faces.total, [&](auto emit) {
    Count start = 0;
    for (auto end : ends) {
      emit(3);
      emit(end - start);
      while (start < end)
        emit(unique.Id(corners[start++]));
    }
  });
  file.Points(points, [&](auto emit) {
    unique.Owned([&](Key const& key) {
      Key x{};
      for (int d = 0; d < 3; ++d)
        x[d] = fine.ProbLo(d) +
               (key[d] + (axis == d ? 0.5 : 0.)) * fine.CellSize(d);
      emit(x[0], x[1], x[2]);
    });
  });
  file.Field(FieldDescriptor{"fluid_fraction", H5T_NATIVE_DOUBLE, 1,
                             FieldLifetime::Static},
             faces, [&](auto emit) {
               for (auto const& cell : cells)
                 emit(cell.fraction);
             });
  file.Field(
      FieldDescriptor{"cell_kind", H5T_NATIVE_UINT8, 1, FieldLifetime::Static},
      faces, [&](auto emit) {
        for (auto const& cell : cells)
          emit(cell.kind);
      });
  file.Field(FieldDescriptor{"fluid_valid", H5T_NATIVE_UINT8, 1,
                             FieldLifetime::Static},
             faces, [&](auto emit) {
               for (auto const& cell : cells)
                 emit(cell.kind >= 2);
             });
  file.Field(
      FieldDescriptor{"rho", H5T_NATIVE_DOUBLE, 1, FieldLifetime::PerFrame},
      faces, [&](auto emit) {
        for (auto const& cell : cells)
          emit(cell.rho);
      });
  file.Field(FieldDescriptor{"velocity", H5T_NATIVE_DOUBLE, 3,
                             FieldLifetime::PerFrame},
             faces, [&](auto emit) {
               for (auto const& cell : cells)
                 emit(cell.u[0], cell.u[1], cell.u[2]);
             });
  file.Field(FieldDescriptor{"refinement_level", H5T_NATIVE_INT32, 1,
                             FieldLifetime::Static},
             faces, [&](auto emit) {
               for (auto const& cell : cells)
                 emit(cell.level);
             });
  file.Field(FieldDescriptor{"cell_width", H5T_NATIVE_DOUBLE, 1,
                             FieldLifetime::Static},
             faces, [&](auto emit) {
               for (auto const& cell : cells)
                 emit(levels[cell.level]->DomainGeometry().CellSize(0));
             });
  file.Publish();
  amrex::Print() << "LBM_SAMPLE_PLANE path=" << path << " axis=" << axis
                 << " cells=" << faces.total << '\n';
}

void WriteSurfaceXdmf(std::string const& path, LBM3D const& finest,
                      int coarse_step, std::vector<SurfelBoxData> const& boxes,
                      std::span<double const> densities,
                      MeshLayout& layout_plan, int first_step) {
  BL_PROFILE("LBM.WriteSurfaceXdmf");
  auto const& state = finest.DistributionState();
  auto const& layout = state.boxArray();
  auto const& mapping = state.DistributionMap();
  SharedPoints unique;
  auto& [points, mixed, faces] = layout_plan;
  if (!faces.total) {
    BL_PROFILE("LBM.BuildSurfaceTopology");
    Count length = 0, polygons = 0;
    for (std::size_t i = 0; i < boxes.size(); ++i) {
      auto const& box = boxes[i];
      for (auto const& face : box.facets) {
        AMREX_ALWAYS_ASSERT(face.vertices.size() >= 3);
        auto cell = amrex::IntVect(face.surfel_cell);
        auto neighbours = amrex::grow(amrex::Box(cell, cell), 1);
        length += 2 + face.vertices.size();
        ++polygons;
        for (auto const& key : face.vertices)
          unique.Add(key, box.box_id);
        if (!layout[box.box_id].contains(neighbours))
          for (auto const& hit : layout.intersections(neighbours))
            for (auto const& key : face.vertices)
              unique.Share(key, mapping[hit.first]);
      }
    }
    auto identity = [](Key key) { return key; };
    points = unique.Number(identity, identity);
    mixed = NumberRows(length);
    faces = NumberRows(polygons);
  }
  AMREX_ALWAYS_ASSERT(densities.size() == std::size_t(faces.local));
  MeshFile file(path, finest.Time(), coarse_step, "Surface", first_step);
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
  file.Field(
      FieldDescriptor{"rho", H5T_NATIVE_DOUBLE, 1, FieldLifetime::PerFrame},
      faces, [&](auto emit) {
        for (double rho : densities)
          emit(rho);
      });
  file.Publish();
  amrex::Print() << "LBM_SURFEL_DENSITY path=" << path
                 << " sampling=fluid_side_affine_centroid\n";
}
} // namespace lbm3d
