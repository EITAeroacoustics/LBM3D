// Cross-partition readback. Only the sparse directory is replicated.
// Each rank requests its face rows, connectivity and incident vertices.
#include "FwhPackage.H"
#include "FwhIntegrity.H"
#include <limits>

#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <hdf5.h>
#include <algorithm>
#include <cstdint>
#include <set>
#include <utility>
#include <string_view>
#include <map>
#include <numeric>
#include <cmath>
#include <bit>

namespace lbm3d::case_io {
namespace {
using Id = std::int64_t;
namespace mpi = amrex::ParallelDescriptor;
using Rows = std::vector<std::pair<Id, Id>>;
void Check(bool ok, std::string const& detail) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ok, "FW-H readback: " + detail);
}
void Extend(Rows& rows, Id a, Id b) {
  if (!rows.empty() && a <= rows.back().second)
    rows.back().second = std::max(b, rows.back().second);
  else
    rows.emplace_back(a, b);
}
struct Reader {
  hid_t group, transfer;
  template <class T>
  std::vector<T> Read(char const* name, hid_t type, Rows const* rows = nullptr,
                      int width = 1, Id expected = -1) const {
    auto dataset = H5Dopen2(group, name, H5P_DEFAULT);
    Check(dataset >= 0, name);
    auto stored = H5Dget_type(dataset);
    auto disk = type == H5T_NATIVE_DOUBLE  ? H5T_IEEE_F64LE
                : type == H5T_NATIVE_INT64 ? H5T_STD_I64LE
                : (std::string_view(name) == "patch_id" ||
                   std::string_view(name) == "interpolation_type")
                    ? H5T_STD_U8LE
                    : H5T_STD_I32LE;
    Check(H5Tequal(stored, disk) > 0 && H5Tclose(stored) >= 0, name);
    auto space = H5Dget_space(dataset);
    Check(H5Sget_simple_extent_ndims(space) == (width == 1 ? 1 : 2), name);
    hsize_t dims[2] = {0, 1};
    Check(H5Sget_simple_extent_dims(space, dims, nullptr) ==
                  (width == 1 ? 1 : 2) &&
              dims[1] == hsize_t(width),
          name);
    Check(dims[0] <= hsize_t(INT64_MAX / width) &&
              (expected < 0 || dims[0] == hsize_t(expected)),
          name);
    hsize_t n = dims[0];
    if (rows) {
      Check(H5Sselect_none(space) >= 0, name);
      n = 0;
      for (auto [a, b] : *rows) {
        Check(a >= 0 && a < b && hsize_t(b) <= dims[0], name);
        hsize_t start[] = {hsize_t(a), 0}, count[] = {hsize_t(b - a), dims[1]};
        Check(H5Sselect_hyperslab(space, H5S_SELECT_OR, start, nullptr, count,
                                  nullptr) >= 0,
              name);
        n += b - a;
      }
    }
    Check(n <= std::vector<T>().max_size() / width, name);
    n *= width;
    std::vector<T> values(n);
    auto size = std::max<hsize_t>(1, n);
    auto memory = H5Screate_simple(1, &size, nullptr);
    if (!n)
      Check(H5Sselect_none(memory) >= 0, name);
    T dummy{};
    Check(H5Dread(dataset, type, memory, space, transfer,
                  n ? values.data() : &dummy) >= 0,
          name);
    Check(H5Sclose(memory) >= 0 && H5Sclose(space) >= 0 &&
              H5Dclose(dataset) >= 0,
          name);
    return values;
  }
  Id Integer(char const* key) const {
    auto attr = H5Aopen(group, key, H5P_DEFAULT);
    auto space = H5Aget_space(attr);
    auto type = H5Aget_type(attr);
    Id result;
    Check(H5Sget_simple_extent_type(space) == H5S_SCALAR &&
              H5Tequal(type, H5T_STD_I64LE) > 0 &&
              H5Aread(attr, H5T_NATIVE_INT64, &result) >= 0,
          key);
    Check(H5Tclose(type) >= 0 && H5Sclose(space) >= 0 && H5Aclose(attr) >= 0,
          key);
    return result;
  }
  void Numeric(char const* key, hid_t disk, hid_t memory, void* data,
               int size) const {
    auto attr = H5Aopen(group, key, H5P_DEFAULT);
    auto space = H5Aget_space(attr);
    auto type = H5Aget_type(attr);
    Check(H5Sget_simple_extent_ndims(space) == int(size > 1) &&
              H5Sget_simple_extent_npoints(space) == size &&
              H5Tequal(type, disk) > 0 && H5Aread(attr, memory, data) >= 0,
          key);
    Check(H5Tclose(type) >= 0 && H5Sclose(space) >= 0 && H5Aclose(attr) >= 0,
          key);
  }
  void Shape(FwhDescription& mesh, std::string const& type) const {
    mesh.text["type"] = type;
    mesh.text["cut_scale"] = Text("cut_scale");
    auto numbers = [&](char const* name, int count) {
      auto& values = mesh.numbers[name];
      values.resize(count);
      Numeric(name, H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, values.data(), count);
      for (auto value : values)
        Check(std::isfinite(value), name);
    };
    if (type == "box") {
      for (auto name : {"requested_lower", "requested_upper", "actual_lower",
                        "actual_upper", "shift_lower", "shift_upper"})
        numbers(name, 3);
    } else if (type == "implicit") {
      mesh.text["expression"] = Text("expression");
      mesh.text["sign"] = Text("sign");
      Numeric("search_explicit", H5T_STD_U8LE, H5T_NATIVE_UINT8,
              &mesh.search_explicit, 1);
      Check(mesh.search_explicit <= 1 && mesh.text["sign"] == "positive_inside",
            "implicit attributes");
      numbers("search_lower", 3);
      numbers("search_upper", 3);
    } else {
      numbers("center", 3);
      numbers("radius", 1);
      if (type == "cylinder") {
        mesh.text["axis"] = Text("axis");
        numbers("length", 1);
        for (auto name : {"requested_caps", "actual_caps", "shift_caps"})
          numbers(name, 2);
      }
    }
  }
  std::string Text(char const* key) const {
    auto attr = H5Aopen(group, key, H5P_DEFAULT);
    auto type = H5Aget_type(attr);
    auto space = H5Aget_space(attr);
    Check(H5Sget_simple_extent_type(space) == H5S_SCALAR &&
              H5Sclose(space) >= 0 && H5Tget_class(type) == H5T_STRING &&
              H5Tis_variable_str(type) == 0,
          key);
    std::string value(H5Tget_size(type), ' ');
    Check(H5Aread(attr, type, value.data()) >= 0, key);
    H5Tclose(type);
    H5Aclose(attr);
    return value;
  }
};

// Only planar limits coincide with the cut vertices. Do not apply a
// radius equality test to polygonal approximations of curved surfaces.
void CheckLimits(FwhDescription const& shape, std::vector<double> const& xyz,
                 std::string const& name) {
  auto const& type = shape.text.at("type");
  if (type != "box" && type != "cylinder")
    return;
  std::array<double, 6> limits;
  limits.fill(-std::numeric_limits<double>::infinity());
  for (std::size_t i = 0; i < xyz.size(); ++i) {
    int d = i % 3;
    limits[d] = std::max(limits[d], -xyz[i]);
    limits[d + 3] = std::max(limits[d + 3], xyz[i]);
  }
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, limits.data(), 6, MPI_DOUBLE,
                               MPI_MAX, mpi::Communicator()));
  auto match = [&](int d, double lower, double upper) {
    double tolerance = 128 * std::numeric_limits<double>::epsilon() *
                       std::max({1., std::abs(lower), std::abs(upper)});
    Check(lower < upper && std::abs(limits[d] + lower) <= tolerance &&
              std::abs(limits[d + 3] - upper) <= tolerance,
          "surface identity " + name +
              " actual limits disagree with vertices on axis " +
              std::to_string(d));
  };
  if (type == "box") {
    for (int d = 0; d < 3; ++d)
      match(d, shape.numbers.at("actual_lower")[d],
            shape.numbers.at("actual_upper")[d]);
  } else {
    auto const& axis = shape.text.at("axis");
    auto const d = std::string_view("xyz").find(axis);
    Check(axis.size() == 1 && d < 3,
          "surface identity " + name + " invalid axis");
    auto const& caps = shape.numbers.at("actual_caps");
    match(d, caps[0], caps[1]);
  }
}
} // namespace

std::string FwhDescription::Bind(std::uint64_t rows) const {
  using namespace fwh_integrity;
  Word state = Mix(rows ^ 3);
  auto append = [&](std::string const& value) {
    state = Mix(state ^ value.size());
    for (unsigned char byte : value)
      state = (state ^ byte) * 1099511628211ULL;
  };
  for (auto const& [key, value] : text) {
    append(key);
    append(value);
  }
  state = Mix(state ^ search_explicit);
  for (auto const& [key, values] : numbers) {
    append(key);
    state = Mix(state ^ values.size());
    for (double value : values)
      state = Mix(state ^ Bits(value));
  }
  return Hex(state);
}
std::vector<FwhPoint>
ReadFwhPoints(std::string const& directory, LoadedCasePackage const& package,
              FwhEntry const& entry,
              std::vector<amrex::DistributionMapping> const& mappings,
              FwhMesh* mesh) {
  auto access = H5Pcreate(H5P_FILE_ACCESS);
  Check(H5Pset_fapl_mpio(access, mpi::Communicator(), MPI_INFO_NULL) >= 0,
        "MPIO");
  auto file =
      H5Fopen((directory + "/Fwh/Geometry.h5").c_str(), H5F_ACC_RDONLY, access);
  Check(file >= 0 && H5Pclose(access) >= 0, "open Geometry.h5");
  auto transfer = H5Pcreate(H5P_DATASET_XFER);
  Check(H5Pset_dxpl_mpio(transfer, H5FD_MPIO_COLLECTIVE) >= 0,
        "collective read");
  Reader root{file, transfer};
  std::string names;
  Id first = -1, total = 0;
  for (auto const& item : package.fwh) {
    if (!names.empty())
      names += ' ';
    names += item.name;
    if (entry.name == item.name)
      first = total;
    Check(item.count < INT64_MAX - total, "count overflow");
    total += item.count;
  }
  Check(root.Text("format") == "LBM3D_FWH_PACKAGE" &&
            root.Text("units") == "dimensionless" &&
            root.Integer("layout_version") == 3 &&
            root.Text("surface_names") == names &&
            root.Integer("surfel_count") == total,
        "package identity");
  auto group = H5Gopen2(file, ("/surfaces/" + entry.name).c_str(), H5P_DEFAULT);
  Reader reader{group, transfer};
  Check(first >= 0 && group >= 0 && reader.Integer("first_surfel") == first &&
            reader.Integer("level") == entry.level &&
            reader.Integer("surfel_count") == entry.count,
        "manifest " + entry.name);
  std::vector<FwhPoint> points;
  auto cut = reader.Integer("cut_level");
  Check(cut >= entry.level && cut < LevelCount(package) &&
            int(mappings.size()) == LevelCount(package),
        "cut level");
  if (mesh)
    mesh->cut_level = cut;
  std::vector<int> mapping, levels, blocks;
  for (int l = 0; l <= cut; ++l) {
    Check(mappings[l].size() == LevelBoxes(package, l).size(),
          "wrong block mapping");
    for (int i = 0; i < mappings[l].size(); ++i) {
      mapping.push_back(mappings[l][i]);
      levels.push_back(l);
      blocks.push_back(i);
    }
  }
  auto ids = reader.Read<Id>("block_id", H5T_NATIVE_INT64);
  auto offsets = reader.Read<Id>("block_surfel_offsets", H5T_NATIVE_INT64);
  Check(offsets.size() == ids.size() + 1 && offsets.front() == 0 &&
            offsets.back() == entry.count,
        "block offsets");
  auto vertex_offsets =
      reader.Read<Id>("block_vertex_offsets", H5T_NATIVE_INT64);
  Check(vertex_offsets.size() == offsets.size() &&
            vertex_offsets.front() == 0 &&
            std::is_sorted(vertex_offsets.begin(), vertex_offsets.end()),
        "vertex offsets");
  Rows faces, limits;
  std::vector<int> owner;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    Check(ids[i] >= 0 && ids[i] < Id(mapping.size()) &&
              (!i || ids[i] > ids[i - 1]) && offsets[i] < offsets[i + 1],
          "block order");
    if (mapping[ids[i]] != mpi::MyProc())
      continue;
    Extend(faces, offsets[i], offsets[i + 1]);
    Extend(limits, offsets[i], offsets[i + 1] + 1);
    owner.insert(owner.end(), offsets[i + 1] - offsets[i], ids[i]);
  }
  auto const start =
      reader.Read<Id>("offsets", H5T_NATIVE_INT64, &limits, 1, entry.count + 1);
  Rows references;
  std::size_t pos = 0;
  std::vector<Id> local{0};
  for (auto [a, b] : faces) {
    Check(start[pos] >= 0 && (!a ? start[pos] == 0 : true), "invalid offsets");
    Extend(references, start[pos], start[pos + b - a]);
    for (Id j = a; j < b; ++j, ++pos) {
      Check(start[pos + 1] > start[pos], "nonmonotone offsets");
      auto k = start[pos + 1] - start[pos];
      Check(k >= 3 && k <= vertex_offsets.back(), "ring size");
      local.push_back(local.back() + k);
    }
    ++pos;
  }
  auto indices = reader.Read<Id>("connectivity", H5T_NATIVE_INT64, &references);
  std::set<Id> unique(indices.begin(), indices.end());
  Rows vertices;
  std::map<Id, std::size_t> index;
  for (Id v : unique) {
    Check(v >= 0 && v < vertex_offsets.back(), "invalid vertex index");
    Extend(vertices, v, v + 1);
    index.emplace(v, index.size());
  }
  auto vid = reader.Read<Id>("vertex_id", H5T_NATIVE_INT64, &vertices, 1,
                             vertex_offsets.back());
  auto xyz = reader.Read<double>("vertices", H5T_NATIVE_DOUBLE, &vertices, 3,
                                 vertex_offsets.back());
  auto sid =
      reader.Read<Id>("surfel_id", H5T_NATIVE_INT64, &faces, 1, entry.count);
  auto patch =
      reader.Read<int>("patch_id", H5T_NATIVE_INT, &faces, 1, entry.count);
  auto level =
      reader.Read<int>("level", H5T_NATIVE_INT, &faces, 1, entry.count);
  auto area =
      reader.Read<double>("area", H5T_NATIVE_DOUBLE, &faces, 1, entry.count);
  auto centroid = reader.Read<double>("centroid", H5T_NATIVE_DOUBLE, &faces, 3,
                                      entry.count);
  auto cells =
      reader.Read<Id>("cell", H5T_NATIVE_INT64, &faces, 3, entry.count);
  auto const type = reader.Text("type");
  auto const half = reader.Text("cut_scale") == "half_cell";
  Check(type == "box" || type == "sphere" || type == "cylinder" ||
            type == "implicit",
        "type");
  Check(half || reader.Text("cut_scale") == "cell", "cut_scale");
  auto starts = reader.Read<Id>("support_offsets", H5T_NATIVE_INT64, &limits, 1,
                                entry.count + 1);
  Rows ranges;
  std::vector<Id> rows{0};
  pos = 0;
  for (auto [a, b] : faces) {
    Check(starts[pos] >= 0 && (a || !starts[pos]), "support offset");
    for (Id i = 0; i < b - a; ++i) {
      Check(starts[pos + i + 1] > starts[pos + i], "support offset order");
      auto n = starts[pos + i + 1] - starts[pos + i];
      Check(n > 0 && n <= 8, "support count");
      rows.push_back(rows.back() + n);
    }
    Check(ranges.empty() || ranges.back().second < starts[pos],
          "overlapping support ranges");
    Extend(ranges, starts[pos], starts[pos + b - a]);
    pos += b - a + 1;
  }
  auto methods = reader.Read<int>("interpolation_type", H5T_NATIVE_INT, &faces,
                                  1, entry.count);
  auto sl = reader.Read<int>("support_level", H5T_NATIVE_INT, &ranges);
  auto sc = reader.Read<Id>("support_cell", H5T_NATIVE_INT64, &ranges, 3);
  auto sw = reader.Read<double>("support_weight", H5T_NATIVE_DOUBLE, &ranges);
  Check(Id(sl.size()) == rows.back() && sw.size() == sl.size() &&
            sc.size() == 3 * sw.size(),
        "support extent");
  points.reserve(sid.size());
  std::uint64_t digest = 0;
  for (std::size_t i = 0; i < sid.size(); ++i) {
    Check(level[i] == levels[owner[i]] && level[i] >= entry.level &&
              area[i] > 0,
          "level or area");
    std::uint64_t hash = 14695981039346656037ULL;
    auto add = [&](std::uint64_t bits) {
      hash = (hash ^ bits) * 1099511628211ULL;
    };
    add(cut);
    add(entry.level);
    add(level[i]);
    Check(methods[i] == 0 || methods[i] == 1, "invalid interpolation");
    FwhStencil st;
    st.mixed = methods[i];
    st.count = rows[i + 1] - rows[i];
    add(st.mixed);
    add(st.count);
    for (Id j = rows[i]; j < rows[i + 1]; ++j) {
      auto& src = st.sources[j - rows[i]];
      Check(sl[j] >= entry.level && sl[j] < LevelCount(package) &&
                std::isfinite(sw[j]) && sw[j] != 0.,
            "invalid support");
      src.level = sl[j];
      add(src.level);
      for (int d = 0; d < 3; ++d) {
        Check(std::in_range<int>(sc[3 * j + d]), "support cell");
        src.cell[d] = sc[3 * j + d];
        add(src.cell[d]);
      }
      src.weight = sw[j];
      add(std::bit_cast<std::uint64_t>(src.weight));
    }
    add(half);
    add(type == "box" ? 0 : type == "cylinder" ? 1 : type == "sphere" ? 2 : 3);
    add(sid[i]);
    add(patch[i]);
    add(std::bit_cast<std::uint64_t>(area[i]));
    std::array<double, 3> point;
    amrex::IntVect cell;
    for (int d = 0; d < 3; ++d) {
      point[d] = centroid[3 * i + d];
      Check(std::in_range<int>(cells[3 * i + d]) && std::isfinite(point[d]),
            "invalid parent cell or centroid");
      cell[d] = cells[3 * i + d];
      add(cell[d]);
      add(std::bit_cast<std::uint64_t>(point[d]));
    }
    Check(LevelBoxes(package, level[i])[blocks[owner[i]]].contains(cell),
          "wrong block");
    Check(sid[i] >= 0 && std::isfinite(area[i]), "invalid facet");
    points.push_back({sid[i], point, cell, level[i], st});
    for (Id j = local[i]; j < local[i + 1]; ++j) {
      auto v = index.at(indices.at(j));
      add(vid[v]);
      for (int d = 0; d < 3; ++d)
        add(std::bit_cast<std::uint64_t>(xyz[3 * v + d]));
    }
    digest ^= hash;
  }
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &digest, 1, MPI_UINT64_T, MPI_BXOR,
                               mpi::Communicator()));
  FwhDescription description;
  reader.Shape(description, type);
  CheckLimits(description, xyz, entry.name);
  Check(entry.surface_id == reader.Text("surface_id") &&
            entry.surface_id == description.Bind(digest),
        "surface identity " + entry.name +
            " shape attributes or geometry/stencil digest mismatch");
  if (mesh) {
    mesh->identity = entry.surface_id;
    static_cast<FwhDescription&>(*mesh) = std::move(description);
    // F2 assigned each vertex to the block of its smallest incident
    // stable surfel ID. The sparse block directory therefore supplies
    // the new owner and address to every referencing rank without an
    // exchange of individual vertex keys.
    std::vector<Id> prefix(mpi::NProcs() + 1), base(ids.size());
    for (std::size_t b = 0; b < ids.size(); ++b) {
      auto& count = prefix[mapping[ids[b]] + 1];
      base[b] = count;
      count += vertex_offsets[b + 1] - vertex_offsets[b];
    }
    std::partial_sum(prefix.begin(), prefix.end(), prefix.begin());
    mesh->vertex_begin = prefix[mpi::MyProc()];
    mesh->vertex_count = prefix.back();
    std::map<Id, Id> address;
    for (auto [old, row] : index) {
      auto const b =
          std::upper_bound(vertex_offsets.begin(), vertex_offsets.end(), old) -
          vertex_offsets.begin() - 1;
      int const rank = mapping[ids[b]];
      auto next = prefix[rank] + base[b] + (old - vertex_offsets[b]);
      address.emplace(old, next);
      if (rank != mpi::MyProc())
        continue;
      Check(next == mesh->vertex_begin + Id(mesh->vertex_ids.size()),
            "vertex row gap");
      mesh->vertex_ids.push_back(vid[row]);
      for (int d = 0; d < 3; ++d)
        mesh->vertices.push_back(xyz[3 * row + d]);
    }
    Check(mesh->vertex_begin + Id(mesh->vertex_ids.size()) ==
              prefix[mpi::MyProc() + 1],
          "incomplete vertex ownership");
    std::vector<std::size_t> order(sid.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](auto i, auto j) { return sid[i] < sid[j]; });
    for (auto row : order) {
      mesh->areas.push_back(area[row]);
      mesh->patches.push_back(patch[row]);
      mesh->offsets.push_back(mesh->connectivity.size());
      for (Id k = local[row]; k < local[row + 1]; ++k)
        mesh->connectivity.push_back(address.at(indices.at(k)));
    }
  }
  Check(H5Gclose(group) >= 0 && H5Pclose(transfer) >= 0 && H5Fclose(file) >= 0,
        "close geometry");
  std::sort(points.begin(), points.end(),
            [](auto const& a, auto const& b) { return a.id < b.id; });
  for (std::size_t i = 1; i < points.size(); ++i)
    Check(points[i].id != points[i - 1].id, "duplicate local ID");
  return points;
}
} // namespace lbm3d::case_io
