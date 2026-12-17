#include "FwhLayout.H"
#include <FwhPackage.H>
#include <AMReX_ParallelDescriptor.H>
#include <hdf5.h>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <cmath>

namespace lbm3d::preprocess::fwh {
namespace mpi = amrex::ParallelDescriptor;
namespace {
using Shape = input::FwhShape;
// Fail the MPI job before any rank can publish Complete after a local HDF5
// error.
template <class T> T Require(T status, std::string const& what) {
  if (status < 0)
    amrex::Abort("FW-H parallel HDF5 failure in Geometry.h5: " + what);
  return status;
}
void Attribute(hid_t obj, char const* key, hid_t disk, hid_t mem,
               void const* data, hsize_t n = 0) {
  auto space = Require(
      n ? H5Screate_simple(1, &n, nullptr) : H5Screate(H5S_SCALAR), key);
  auto a =
      Require(H5Acreate2(obj, key, disk, space, H5P_DEFAULT, H5P_DEFAULT), key);
  Require(H5Awrite(a, mem, data), key);
  Require(H5Aclose(a), key);
  Require(H5Sclose(space), key);
}
void Text(hid_t obj, char const* key, std::string const& value) {
  auto type = Require(H5Tcopy(H5T_C_S1), key);
  Require(H5Tset_size(type, value.size()), key);
  Require(H5Tset_strpad(type, H5T_STR_NULLPAD), key);
  Require(H5Tset_cset(type, H5T_CSET_UTF8), key);
  Attribute(obj, key, type, type, value.data());
  Require(H5Tclose(type), key);
}
void Integer(hid_t obj, char const* key, Id value) {
  Attribute(obj, key, H5T_STD_I64LE, H5T_NATIVE_INT64, &value);
}
char const* Type(input::FwhSurface const& spec) {
  constexpr char const* names[] = {"box", "cylinder", "sphere", "implicit"};
  return names[static_cast<int>(spec.shape)];
}
case_io::FwhDescription Description(Surface const& s) {
  auto const& spec = s.request;
  case_io::FwhDescription shape;
  shape.text["type"] = Type(spec);
  shape.text["cut_scale"] = spec.half_cell ? "half_cell" : "cell";
  auto vector = [&](char const* key, auto const& values) {
    shape.numbers[key].assign(values.begin(), values.end());
  };
  if (spec.shape == Shape::Box) {
    vector("requested_lower", s.requested.lower);
    vector("requested_upper", s.requested.upper);
    vector("actual_lower", s.actual.lower);
    vector("actual_upper", s.actual.upper);
    vector("shift_lower", s.shift.lower);
    vector("shift_upper", s.shift.upper);
  } else if (spec.shape == Shape::Implicit) {
    shape.text["expression"] = spec.expression;
    shape.text["sign"] = "positive_inside";
    shape.search_explicit = spec.search_explicit;
    vector("search_lower", s.requested.lower);
    vector("search_upper", s.requested.upper);
  } else {
    vector("center", spec.center);
    shape.numbers["radius"] = {spec.radius};
    if (spec.shape == Shape::Cylinder) {
      int const axis = spec.axis;
      shape.text["axis"] = std::string(1, "xyz"[axis]);
      shape.numbers["length"] = {spec.length};
      auto caps = [&](Bounds const& b) {
        return std::array<double, 2>{b.lower[axis], b.upper[axis]};
      };
      vector("requested_caps", caps(s.requested));
      vector("actual_caps", caps(s.actual));
      vector("shift_caps", caps(s.shift));
    }
  }
  return shape;
}

void Describe(hid_t group, Surface const& s, std::string const& identity,
              Id first, case_io::FwhDescription const& shape) {
  Integer(group, "first_surfel", first);
  Integer(group, "surfel_count", s.global_count);
  Integer(group, "level", s.base);
  Integer(group, "cut_level", s.level);
  Text(group, "surface_id", identity);
  for (auto const& [key, value] : shape.text)
    Text(group, key.c_str(), value);
  for (auto const& [key, values] : shape.numbers)
    Attribute(group, key.c_str(), H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE,
              values.data(), values.size() == 1 ? 0 : values.size());
  if (s.request.shape == Shape::Implicit)
    Attribute(group, "search_explicit", H5T_STD_U8LE, H5T_NATIVE_UINT8,
              &shape.search_explicit);
}

struct Table {
  hid_t group, transfer;
  void Write(char const* key, hid_t disk, hid_t native, Id rows, int cols,
             Selection const& selected, void const* data) const {
    hsize_t dims[] = {hsize_t(rows), hsize_t(cols)};
    int const rank = cols == 1 ? 1 : 2;
    auto space = Require(H5Screate_simple(rank, dims, nullptr), key);
    auto creation = Require(H5Pcreate(H5P_DATASET_CREATE), key);
    Require(H5Pset_fill_time(creation, H5D_FILL_TIME_NEVER), key);
    auto dataset = Require(
        H5Dcreate2(group, key, disk, space, H5P_DEFAULT, creation, H5P_DEFAULT),
        key);
    Require(H5Pclose(creation), key);
    Require(H5Sselect_none(space), key);
    hsize_t local = 0;
    for (auto range : selected) {
      hsize_t start[] = {hsize_t(range.start), 0},
              count[] = {hsize_t(range.count), hsize_t(cols)};
      Require(H5Sselect_hyperslab(space, H5S_SELECT_OR, start, nullptr, count,
                                  nullptr),
              key);
      local += range.count;
    }
    dims[0] = std::max<hsize_t>(local, 1);
    auto memory = Require(H5Screate_simple(rank, dims, nullptr), key);
    if (!local)
      Require(H5Sselect_none(memory), key);
    double dummy = 0;
    Require(H5Dwrite(dataset, native, memory, space, transfer,
                     local ? data : &dummy),
            key);
    Require(H5Sclose(memory), key);
    Require(H5Sclose(space), key);
    Require(H5Dclose(dataset), key);
  }
  void Ids(char const* key, Id count, Selection const& selection,
           std::vector<Id> const& data, int cols = 1) const {
    Write(key, H5T_STD_I64LE, H5T_NATIVE_INT64, count, cols, selection,
          data.data());
  }
  void Index(char const* key, std::vector<Id> const& data) const {
    Id const n = data.size();
    Id const a = n * mpi::MyProc() / mpi::NProcs(),
             b = n * (mpi::MyProc() + 1) / mpi::NProcs();
    Write(key, H5T_STD_I64LE, H5T_NATIVE_INT64, n, 1,
          a == b ? Selection{} : Selection{{a, b - a}}, data.data() + a);
  }
};
hid_t Group(hid_t parent, char const* name) {
  return Require(
      H5Gcreate2(parent, name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), name);
}
void Geometry(Table table, Surface const& s, Layout const& layout) {
  auto const nf = layout.faces.back(), nv = layout.vertices.back(),
             nc = layout.references.back();
  auto const& faces = layout.face_rows;
  table.Index("block_id", layout.blocks);
  table.Index("block_surfel_offsets", layout.faces);
  table.Index("block_vertex_offsets", layout.vertices);
  std::vector<Id> ids, offsets, connectivity, mixed, cells;
  std::vector<Point> points, centroids, normals;
  std::vector<double> areas;
  std::vector<std::uint8_t> patches;
  std::vector<std::int32_t> levels, source_levels;
  std::vector<Id> starts, source_cells;
  std::vector<double> weights, condition;
  std::vector<std::uint8_t> method;
  Id support = 0, ns = layout.supports.back();
  for (auto i : layout.owned) {
    ids.push_back(s.vertices[i].id);
    points.push_back(s.vertices[i].position);
  }
  table.Ids("vertex_id", nv, layout.vertex_rows, ids);
  table.Write("vertices", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, nv, 3,
              layout.vertex_rows, points.data());
  ids.clear();
  std::size_t b = 0;
  Id next = 0;
  int previous = -1;
  for (auto const& f : s.facets) {
    if (previous != f.block) {
      while (layout.blocks.at(b) != f.block)
        ++b;
      next = layout.references[b];
      support = layout.supports[b];
      previous = f.block;
    }
    ids.push_back(f.id);
    levels.push_back(f.level);
    starts.push_back(support);
    method.push_back(f.stencil.mixed);
    condition.push_back(f.stencil.condition);
    for (int j = 0; j < f.stencil.count; ++j) {
      auto const& src = f.stencil.sources[j];
      source_levels.push_back(src.level);
      weights.push_back(src.weight);
      ++support;
      for (int d = 0; d < 3; ++d)
        source_cells.push_back(src.cell[d]);
    }
    patches.push_back(f.patch);
    centroids.push_back(f.centroid);
    areas.push_back(f.area);
    for (int d = 0; d < 3; ++d)
      cells.push_back(f.cell[d]);
    offsets.push_back(next);
    next += f.count;
    mixed.push_back(3);
    mixed.push_back(f.count);
    Point normal{};
    for (std::size_t j = 0; j < f.count; ++j) {
      auto const i = s.connectivity[f.first + j];
      auto const& a = s.vertices[i].position;
      auto const& z =
          s.vertices[s.connectivity[f.first + (j + 1) % f.count]].position;
      for (int d = 0; d < 3; ++d) {
        int const x = (d + 1) % 3, y = (d + 2) % 3;
        normal[d] += (a[x] - f.centroid[x]) * (z[y] - f.centroid[y]) -
                     (a[y] - f.centroid[y]) * (z[x] - f.centroid[x]);
      }
      connectivity.push_back(layout.row[i]);
      mixed.push_back(layout.row[i]);
    }
    double const magnitude = std::hypot(normal[0], normal[1], normal[2]);
    if (!(magnitude > 0.))
      amrex::Abort("FW-H collapsed preview polygon");
    for (auto& x : normal)
      x /= magnitude;
    normals.push_back(normal);
  }
  auto offset_rows = faces;
  if (!faces.empty() && faces.back().start + faces.back().count == nf) {
    ++offset_rows.back().count;
    offsets.push_back(nc);
    starts.push_back(ns);
  }
  table.Ids("support_offsets", nf + 1, offset_rows, starts);
  table.Ids("support_cell", ns, layout.support_rows, source_cells, 3);
  table.Write("support_level", H5T_STD_I32LE, H5T_NATIVE_INT32, ns, 1,
              layout.support_rows, source_levels.data());
  table.Write("support_weight", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, ns, 1,
              layout.support_rows, weights.data());
  table.Write("interpolation_type", H5T_STD_U8LE, H5T_NATIVE_UINT8, nf, 1,
              faces, method.data());
  table.Write("condition_frobenius", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, nf, 1,
              faces, condition.data());
  table.Ids("offsets", nf + 1, offset_rows, offsets);
  table.Ids("connectivity", nc, layout.reference_rows, connectivity);
  table.Ids("surfel_id", nf, faces, ids);
  table.Ids("cell", nf, faces, cells, 3);
  table.Write("patch_id", H5T_STD_U8LE, H5T_NATIVE_UINT8, nf, 1, faces,
              patches.data());
  table.Write("level", H5T_STD_I32LE, H5T_NATIVE_INT32, nf, 1, faces,
              levels.data());
  table.Write("centroid", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, nf, 3, faces,
              centroids.data());
  table.Write("area", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, nf, 1, faces,
              areas.data());
  auto preview = Group(table.group, "preview");
  Table sub{preview, table.transfer};
  sub.Ids("mixed", nc + 2 * nf, layout.mixed_rows, mixed);
  sub.Write("normal", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, nf, 3, faces,
            normals.data());
  Require(H5Gclose(preview), "close preview");
}

void Preview(std::ostream& out, std::string const& name, Layout const& layout) {
  auto const n = layout.faces.back();
  auto data = [&](std::string const& key, Id rows, int cols, char const* type,
                  int bytes) {
    out << "<DataItem Format=\"HDF\" NumberType=\"" << type << "\" Precision=\""
        << bytes << "\" Dimensions=\"" << rows;
    if (cols != 1)
      out << " " << cols;
    out << "\">Geometry.h5:/surfaces/" << name << "/" << key << "</DataItem>\n";
  };
  for (bool points : {false, true}) {
    out << "<Grid GridType=\"Uniform\" Name=\"" << name
        << (points ? "_centroids" : "_polygons") << "\">\n";
    if (points)
      out << "<Topology TopologyType=\"Polyvertex\" NumberOfElements=\"" << n
          << "\"/>\n";
    else {
      out << "<Topology TopologyType=\"Mixed\" NumberOfElements=\"" << n
          << "\">\n";
      data("preview/mixed", layout.references.back() + 2 * n, 1, "Int", 8);
      out << "</Topology>\n";
    }
    out << "<Geometry GeometryType=\"XYZ\">\n";
    data(points ? "centroid" : "vertices", points ? n : layout.vertices.back(),
         3, "Float", 8);
    out << "</Geometry>\n";
    auto attr = [&](char const* key, char const* type, int bytes,
                    int cols = 1) {
      out << "<Attribute Name=\"" << key << "\" Center=\""
          << (points ? "Node" : "Cell") << "\" AttributeType=\""
          << (cols == 1 ? "Scalar" : "Vector") << "\">\n";
      data(cols == 3 ? "preview/normal" : key, n, cols, type, bytes);
      out << "</Attribute>\n";
    };
    attr("surfel_id", "Int", 8);
    attr("patch_id", "UInt", 1);
    attr("area", "Float", 8);
    attr("level", "Int", 4);
    attr("normal", "Float", 8, 3);
    out << "</Grid>\n";
  }
}
} // namespace
std::vector<FwhEntry> Process(input::InputSession const& session,
                              InitialGrid const& grid,
                              SpongeDefinition const& sponge,
                              Masks const& masks,
                              std::string const& directory) {
  bool const write = !session.CheckOnly();
  auto const path = std::filesystem::path(directory) / "Fwh";
  hid_t file = -1, root = -1, transfer = -1;
  std::ostringstream xml;
  if (write) {
    if (mpi::IOProcessor() && !std::filesystem::create_directory(path))
      amrex::Abort("cannot create Fwh directory");
    mpi::Barrier();
    auto access = Require(H5Pcreate(H5P_FILE_ACCESS), "file access");
    Require(H5Pset_fapl_mpio(access, mpi::Communicator(), MPI_INFO_NULL),
            "MPIO");
    file = Require(H5Fcreate((path / "Geometry.h5").c_str(), H5F_ACC_EXCL,
                             H5P_DEFAULT, access),
                   "create");
    Require(H5Pclose(access), "file access");
    transfer = Require(H5Pcreate(H5P_DATASET_XFER), "transfer");
    Require(H5Pset_dxpl_mpio(transfer, H5FD_MPIO_COLLECTIVE),
            "collective mode");
    Text(file, "format", "LBM3D_FWH_PACKAGE");
    Integer(file, "layout_version", 3);
    Text(file, "units", "dimensionless");
    root = Group(file, "surfaces");
    xml << "<?xml version=\"1.0\"?>\n<Xdmf Version=\"3.0\"><Domain>\n";
  }
  Id total = 0;
  std::string names;
  std::vector<FwhEntry> entries;
  for (auto const& spec : session.FwhSurfaces()) {
    std::ostringstream report;
    auto s = Resolve(spec, grid, sponge, masks, report);
    auto layout = Order(s, grid);
    auto shape = Description(s);
    auto const identity = shape.Bind(layout.row_digest);
    if (s.global_count > INT64_MAX - total)
      throw std::overflow_error("FW-H package row count overflow");
    report << " vertices=" << layout.vertices.back() << " type=" << Type(spec)
           << " cut_scale=" << (spec.half_cell ? "half_cell" : "cell")
           << " surface_id=" << identity;
    if (spec.shape == Shape::Cylinder || spec.shape == Shape::Sphere)
      report << " center=" << spec.center[0] << "," << spec.center[1] << ","
             << spec.center[2] << " radius=" << spec.radius;
    if (spec.shape == Shape::Cylinder)
      report << " axis=" << "xyz"[spec.axis] << " length=" << spec.length;
    if (spec.shape == Shape::Implicit)
      report << " expression=" << spec.expression;
    session.Report(report.str());
    if (write) {
      auto group = Group(root, spec.name.c_str());
      Describe(group, s, identity, total, shape);
      Geometry({group, transfer}, s, layout);
      Require(H5Gclose(group), "close surface");
      if (mpi::IOProcessor())
        Preview(xml, spec.name, layout);
    }
    if (!names.empty())
      names += " ";
    names += spec.name;
    entries.push_back({spec.name, identity, s.base, s.global_count});
    total += s.global_count;
  }
  if (write) {
    Text(file, "surface_names", names);
    Integer(file, "surfel_count", total);
    Require(H5Gclose(root), "close surfaces");
    Require(H5Pclose(transfer), "close transfer");
    Require(H5Fclose(file), "close geometry");
    if (mpi::IOProcessor()) {
      std::ofstream out(path / "Geometry.xdmf");
      out << xml.str() << "</Domain></Xdmf>\n";
      out.close();
      if (!out)
        amrex::Abort("FW-H failed to publish Geometry.xdmf");
    }
  }
  return entries;
}
} // namespace lbm3d::preprocess::fwh
