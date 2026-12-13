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
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <algorithm>
#include <cstdint>
#ifdef AMREX_USE_HDF5
#include "ScientificFile.H"
#endif

namespace lbm3d {
namespace fs = std::filesystem;
namespace mpi = amrex::ParallelDescriptor;

void PublishSeries(std::string const& path) {
  int failed = 0;
  if (mpi::IOProcessor()) {
    auto xml = fs::path(path).replace_extension(".xdmf");
    auto tmp = xml.string() + ".tmp";
    std::ofstream out(tmp, std::ios::app);
    out << "</Grid>\n</Domain></Xdmf>\n";
    out.close();
    std::error_code error;
    if (out && !fs::exists(xml) && !fs::is_symlink(xml))
      fs::rename(tmp, xml, error);
    else
      failed = 1;
    failed |= bool(error);
  }
  mpi::ReduceIntMax(failed);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!failed,
                                   "Cannot publish XDMF time series: " + path);
}

bool IsScientificOutput(std::string const& path) {
  return path.ends_with(".xdmf") || path.ends_with(".h5");
}

void AddScientificPaths(std::string const& path,
                        std::vector<std::string>& outputs) {
#ifndef AMREX_USE_HDF5
  amrex::Abort("XDMF output requires AMReX_HDF5=ON.");
#endif
  auto stem = fs::path(path).stem().string();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !stem.empty() && stem.find_first_of("<>&\":\r\n") == std::string::npos,
      "Invalid XDMF output filename: " + path);
  auto xml = fs::path(path).replace_extension(".xdmf").string();
  for (auto const& target :
       {xml, xml + ".tmp", fs::path(path).replace_extension(".h5").string()}) {
    auto file = fs::absolute(target);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        fs::is_directory(file.parent_path()) && !fs::exists(file) &&
            !fs::is_symlink(file),
        "Choose a new XDMF output in an existing directory: " + target);
    outputs.push_back(target);
  }
}

#ifdef AMREX_USE_HDF5
namespace {
using Count = std::int64_t;

struct Range {
  Count local, offset = 0, total = 0;
  explicit Range(Count size) : local(size) {
    BL_MPI_REQUIRE(MPI_Exscan(&local, &offset, 1, MPI_INT64_T, MPI_SUM,
                              mpi::Communicator()));
    if (mpi::MyProc() == 0)
      offset = 0;
    BL_MPI_REQUIRE(MPI_Allreduce(&local, &total, 1, MPI_INT64_T, MPI_SUM,
                                 mpi::Communicator()));
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(total > 0 && offset >= 0 &&
                                         offset <= total - local,
                                     "Invalid scientific output dimensions.");
  }
};

using Key = std::array<double, 3>;
struct Vertex {
  Key key;
  double rho;
  Count block;
};

// Only candidate neighbours exchange keys. Reverse the same message order
// to return file IDs, including -1 for vertices not owned by the responder.
template <class T>
void Exchange(std::map<int, std::vector<T>> const& outgoing,
              std::map<int, std::vector<T>>& incoming) {
  static_assert(std::is_trivially_copyable_v<T>);
  constexpr std::size_t batch = 1 << 18;
  std::vector<MPI_Request> requests;
  int tag = mpi::SeqNum();
  for (auto& [peer, values] : incoming)
    for (std::size_t i = 0; i < values.size(); i += batch) {
      auto n = std::min(batch, values.size() - i);
      requests.emplace_back();
      BL_MPI_REQUIRE(MPI_Irecv(values.data() + i, int(n * sizeof(T)), MPI_BYTE,
                               peer, tag, mpi::Communicator(),
                               &requests.back()));
    }
  for (auto const& [peer, values] : outgoing)
    for (std::size_t i = 0; i < values.size(); i += batch) {
      auto n = std::min(batch, values.size() - i);
      BL_MPI_REQUIRE(MPI_Send(values.data() + i, int(n * sizeof(T)), MPI_BYTE,
                              peer, tag, mpi::Communicator()));
    }
  for (auto& request : requests)
    BL_MPI_REQUIRE(MPI_Wait(&request, MPI_STATUS_IGNORE));
}

class SharedPoints {
  struct Entry {
    double rho;
    Count block, id = -1;
    bool owned = true;
  };
  std::map<Key, Entry> m_entries;
  std::map<int, std::set<Key>> m_peers;

public:
  void Add(Key key, double rho, Count block) {
    for (auto& x : key) {
      AMREX_ALWAYS_ASSERT(std::isfinite(x));
      if (x == 0)
        x = 0.;
    }
    auto& entry = m_entries.try_emplace(key, Entry{rho, block}).first->second;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(entry.rho == rho,
                                     "Inconsistent local vertex density.");
    entry.block = std::min(entry.block, block);
  }
  void Share(Key const& key, int peer) {
    if (peer != mpi::MyProc())
      m_peers[peer].insert(key);
  }
  Range Number() {
    std::vector<Count> send(mpi::NProcs()), recv(send.size());
    std::map<int, std::vector<Vertex>> queries, incoming;
    std::map<int, std::vector<Count>> answers, returned;
    for (auto const& [peer, keys] : m_peers) {
      send[peer] = keys.size();
      returned[peer].resize(keys.size());
      for (auto const& key : keys) {
        auto const& entry = m_entries.at(key);
        queries[peer].push_back({key, entry.rho, entry.block});
      }
    }
    BL_MPI_REQUIRE(MPI_Alltoall(send.data(), 1, MPI_INT64_T, recv.data(), 1,
                                MPI_INT64_T, mpi::Communicator()));
    for (int peer = 0; peer < mpi::NProcs(); ++peer)
      if (recv[peer])
        incoming[peer].resize(recv[peer]);
    Exchange(queries, incoming);
    for (auto const& [peer, values] : incoming)
      for (auto const& v : values) {
        auto it = m_entries.find(v.key);
        if (it == m_entries.end())
          continue;
        auto& entry = it->second;
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            entry.rho == v.rho, "Inconsistent cross-rank vertex density.");
        if (v.block < entry.block)
          entry.owned = false;
      }
    Count count = 0;
    for (auto const& item : m_entries)
      count += item.second.owned;
    Range rows(count);
    Count next = rows.offset;
    for (auto& item : m_entries)
      if (item.second.owned)
        item.second.id = next++;
    for (auto const& [peer, values] : incoming)
      for (auto const& v : values) {
        auto it = m_entries.find(v.key);
        answers[peer].push_back(it == m_entries.end() ? -1 : it->second.id);
      }
    Exchange(answers, returned);
    for (auto const& [peer, values] : returned)
      for (std::size_t i = 0; i < values.size(); ++i)
        if (values[i] >= 0) {
          auto& entry = m_entries.at(queries.at(peer)[i].key);
          AMREX_ALWAYS_ASSERT(entry.id < 0);
          entry.id = values[i];
        }
    m_peers.clear();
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
        f(key, entry.rho);
  }
};

class MeshFile : public ScientificFile {
public:
  using ScientificFile::ScientificFile;
  // One bounded buffer per field. Empty owners join all collective rounds.
  template <class T, class Generate>
  void Array(std::string const& name, Range const& rows, int components,
             hid_t type, Generate generate) {
    if (!m_append || Dynamic(name)) {
      hsize_t dims[] = {hsize_t(rows.total), hsize_t(components)};
      auto space = H5Screate_simple(components == 1 ? 1 : 2, dims, nullptr);
      auto create = H5Pcreate(H5P_DATASET_CREATE);
      Check(space >= 0 && create >= 0 &&
            H5Pset_fill_time(create, H5D_FILL_TIME_NEVER) >= 0);
      auto dataset = H5Dcreate2(m_frame, name.c_str(), type, space, H5P_DEFAULT,
                                create, H5P_DEFAULT);
      Check(dataset >= 0 && H5Pclose(create) >= 0);
      constexpr Count capacity = 131072;
      Count max_rows = 0;
      BL_MPI_REQUIRE(MPI_Allreduce(&rows.local, &max_rows, 1, MPI_INT64_T,
                                   MPI_MAX, mpi::Communicator()));
      std::vector<T> buffer(std::max<Count>(1, std::min(capacity, rows.local)) *
                            components);
      Count written = 0, filled = 0;
      auto flush = [&]() {
        hsize_t start[] = {hsize_t(rows.offset + written), 0},
                count[] = {hsize_t(filled), dims[1]};
        hsize_t length = std::max<hsize_t>(1, count[0] * count[1]);
        auto memory = H5Screate_simple(1, &length, nullptr);
        Check(memory >= 0);
        if (filled)
          Check(H5Sselect_hyperslab(space, H5S_SELECT_SET, start, nullptr,
                                    count, nullptr) >= 0);
        else
          Check(H5Sselect_none(space) >= 0 && H5Sselect_none(memory) >= 0);
        Check(H5Dwrite(dataset, type, memory, space, m_transfer,
                       buffer.data()) >= 0);
        Check(H5Sclose(memory) >= 0);
        written += filled;
        filled = 0;
      };
      generate([&](auto... values) {
        Check(sizeof...(values) == components && written + filled < rows.local);
        auto* dest = buffer.data() + filled * components;
        ((*dest++ = static_cast<T>(values)), ...);
        if (++filled == capacity)
          flush();
      });
      Check(written + filled == rows.local);
      if (filled)
        flush();
      for (Count i = (rows.local + capacity - 1) / capacity;
           i < (max_rows + capacity - 1) / capacity; ++i)
        flush();
      Check(H5Sclose(space) >= 0 && H5Dclose(dataset) >= 0);
    }
    m_grid << "<DataItem Format=\"HDF\" NumberType=\""
           << (type == H5T_NATIVE_DOUBLE  ? "Float"
               : type == H5T_NATIVE_UINT8 ? "UInt"
                                          : "Int")
           << "\" Precision=\"" << sizeof(T) << "\" Dimensions=\""
           << rows.total;
    if (components > 1)
      m_grid << " " << components;
    m_grid << "\">" << m_data.filename().string() << ":/" << Prefix(name)
           << name << "</DataItem>\n";
  }

  template <class Generate> void Points(Range const& rows, Generate generate) {
    m_grid << "<Geometry GeometryType=\"XYZ\">";
    Array<double>("points", rows, 3, H5T_NATIVE_DOUBLE, generate);
    m_grid << "</Geometry>\n";
  }

  template <class Generate>
  void Topology(Range const& rows, Count cells, bool mixed, Generate generate) {
    m_grid << "<Topology TopologyType=\"" << (mixed ? "Mixed" : "Quadrilateral")
           << "\" NumberOfElements=\"" << cells << "\">";
    Array<Count>("connectivity", rows, mixed ? 1 : 4, H5T_NATIVE_INT64,
                 generate);
    m_grid << "</Topology>\n";
  }

  template <class Generate>
  void Field(std::string const& name, Range const& rows, int components,
             bool nodes, Generate generate) {
    m_grid << "<Attribute Name=\"" << name << "\" AttributeType=\""
           << (components == 3 ? "Vector" : "Scalar") << "\" Center=\""
           << (nodes ? "Node" : "Cell") << "\">";
    if (name == "fluid_valid" || name == "cell_kind")
      Array<std::uint8_t>(name, rows, components, H5T_NATIVE_UINT8, generate);
    else if (name == "refinement_level")
      Array<std::int32_t>(name, rows, components, H5T_NATIVE_INT32, generate);
    else
      Array<double>(name, rows, components, H5T_NATIVE_DOUBLE, generate);
    m_grid << "</Attribute>\n";
  }
};
} // namespace
#endif

void WritePlaneXdmf(std::string const& path,
                    std::vector<LBM3D const*> const& levels,
                    std::vector<amrex::BoxArray> const& covered, int axis,
                    int index, std::vector<PlaneCell> const& cells,
                    int first_step) {
#ifdef AMREX_USE_HDF5
  BL_PROFILE("LBM.WritePlaneXdmf");
  auto const& fine = levels.back()->DomainGeometry();
  int const offset = index - fine.Domain().smallEnd(axis);
  int const u = (axis + 1) % 3, v = (axis + 2) % 3;
  SharedPoints unique;
  std::vector<Key> corners;
  std::vector<Count> ends;
  AMREX_ALWAYS_ASSERT(levels.size() <= 31);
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
      unique.Add(key, 0., (Count(lev) << 32) + cell.block);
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
  unique.Owned([&](Key const& key, double) {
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
  Range faces(cells.size()), mixed(corners.size() + 2 * ends.size());
  auto points = unique.Number();
  MeshFile file(path, levels.front()->Time(), levels.front()->Step(), "Plane",
                first_step);
  file.Topology(mixed, faces.total, true, [&](auto emit) {
    Count start = 0;
    for (auto end : ends) {
      emit(3);
      emit(end - start);
      while (start < end)
        emit(unique.Id(corners[start++]));
    }
  });
  file.Points(points, [&](auto emit) {
    unique.Owned([&](Key const& key, double) {
      Key x{};
      for (int d = 0; d < 3; ++d)
        x[d] = fine.ProbLo(d) +
               (key[d] + (axis == d ? 0.5 : 0.)) * fine.CellSize(d);
      emit(x[0], x[1], x[2]);
    });
  });
  file.Field("fluid_fraction", faces, 1, false, [&](auto emit) {
    for (auto const& cell : cells)
      emit(cell.fraction);
  });
  file.Field("cell_kind", faces, 1, false, [&](auto emit) {
    for (auto const& cell : cells)
      emit(cell.kind);
  });
  file.Field("fluid_valid", faces, 1, false, [&](auto emit) {
    for (auto const& cell : cells)
      emit(cell.kind >= 2);
  });
  file.Field("rho", faces, 1, false, [&](auto emit) {
    for (auto const& cell : cells)
      emit(cell.rho);
  });
  file.Field("velocity", faces, 3, false, [&](auto emit) {
    for (auto const& cell : cells)
      emit(cell.u[0], cell.u[1], cell.u[2]);
  });
  file.Field("refinement_level", faces, 1, false, [&](auto emit) {
    for (auto const& cell : cells)
      emit(cell.level);
  });
  file.Field("cell_width", faces, 1, false, [&](auto emit) {
    for (auto const& cell : cells)
      emit(cell.width[0]);
  });
  file.Publish();
  amrex::Print() << "LBM_SAMPLE_PLANE path=" << path << " axis=" << axis
                 << " cells=" << faces.total << '\n';
#else
  amrex::Abort("XDMF output requires AMReX_HDF5=ON.");
#endif
}

void WriteSurfaceXdmf(std::string const& path, LBM3D const& finest,
                      int coarse_step, std::vector<SurfelBoxData> const& boxes,
                      std::vector<std::vector<double>> const& densities,
                      int first_step) {
#ifdef AMREX_USE_HDF5
  BL_PROFILE("LBM.WriteSurfaceXdmf");
  auto const& state = finest.DistributionState();
  auto const& layout = state.boxArray();
  auto const& mapping = state.DistributionMap();
  SharedPoints unique;
  Count length = 0, polygons = 0;
  AMREX_ALWAYS_ASSERT(boxes.size() == densities.size());
  for (std::size_t i = 0; i < boxes.size(); ++i) {
    auto const& box = boxes[i];
    std::size_t index = 0;
    for (auto const& face : box.facets) {
      AMREX_ALWAYS_ASSERT(face.vertices.size() >= 3);
      auto cell = amrex::IntVect(face.surfel_cell);
      auto neighbours = amrex::grow(amrex::Box(cell, cell), 1);
      length += 2 + face.vertices.size();
      ++polygons;
      for (auto const& key : face.vertices)
        unique.Add(key, densities[i].at(index++), box.box_id);
      if (!layout[box.box_id].contains(neighbours))
        for (auto const& hit : layout.intersections(neighbours))
          for (auto const& key : face.vertices)
            unique.Share(key, mapping[hit.first]);
    }
    AMREX_ALWAYS_ASSERT(index == densities[i].size());
  }
  auto points = unique.Number();
  Range mixed(length), faces(polygons);
  MeshFile file(path, finest.Time(), coarse_step, "Surface", first_step);
  file.Topology(mixed, faces.total, true, [&](auto emit) {
    for (auto const& box : boxes)
      for (auto const& face : box.facets) {
        emit(3);
        emit(face.vertices.size());
        for (auto const& key : face.vertices)
          emit(unique.Id(key));
      }
  });
  file.Points(points, [&](auto emit) {
    unique.Owned([&](Key const& key, double) { emit(key[0], key[1], key[2]); });
  });
  file.Field("rho", points, 1, true, [&](auto emit) {
    unique.Owned([&](Key const&, double rho) { emit(rho); });
  });
  file.Publish();
  amrex::Print() << "LBM_SURFEL_DENSITY path=" << path
                 << " sampling=fluid_side_affine_vertex\n";
#else
  amrex::Abort("XDMF output requires AMReX_HDF5=ON.");
#endif
}
} // namespace lbm3d
