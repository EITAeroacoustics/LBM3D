#ifndef LBM3D_MESH_FILE_H_
#define LBM3D_MESH_FILE_H_
#include "FieldBuffer.H"
#include "ScientificFile.H"
#include "MeshLayout.H"
#include <algorithm>
#include <type_traits>
namespace lbm3d {
class MeshFile : public ScientificFile {
  static constexpr std::int64_t array_capacity = 131072;
  FieldBuffer<double>* m_encoding = nullptr;

  hid_t m_create = DatasetProperties();
  class Dataset {
    MeshFile& file;
    hid_t space, dataset, type, memory = -1;
    hsize_t previous = 0;
    int components;

  public:
    Dataset(MeshFile& owner, std::string const& name,
            std::span<hsize_t const> shape, hid_t kind)
        : file(owner), type(kind),
          components(shape.size() == 1 ? 1 : int(shape.back())) {
      dataset = file.CreateDataset(file.m_frame, name.c_str(), type, shape,
                                   file.m_create, space);
    }
    Dataset(Dataset const&) = delete;
    Dataset& operator=(Dataset const&) = delete;
    ~Dataset() {
      if (memory >= 0)
        file.Check(H5Sclose(memory) >= 0);
      file.Check(H5Sclose(space) >= 0 && H5Dclose(dataset) >= 0);
    }
    void Write(std::int64_t offset, std::int64_t filled, void const* buffer) {
      hsize_t start[] = {hsize_t(offset), 0},
              count[] = {hsize_t(filled), hsize_t(components)};
      hsize_t length = std::max<hsize_t>(1, count[0] * count[1]);
      if (memory < 0 || previous != count[0]) {
        if (memory >= 0)
          file.Check(H5Sclose(memory) >= 0);
        memory = H5Screate_simple(1, &length, nullptr);
        file.Check(memory >= 0);
        previous = count[0];
      }
      if (filled)
        file.Check(H5Sselect_hyperslab(space, H5S_SELECT_SET, start, nullptr,
                                       count, nullptr) >= 0);
      else
        file.Check(H5Sselect_none(space) >= 0 && H5Sselect_none(memory) >= 0);
      file.Check(H5Dwrite(dataset, type, memory, space,
                          file.m_archive.Transfer(), buffer) >= 0);
    }
  };

  // Only visible row counts determine the collective schedule. Pad shorter
  // owners with empty selections, independent of local readback boundaries.
  template <class Generate, class Encode, class Write>
  void Batches(MeshRows const& rows, std::int64_t capacity, Generate generate,
               Encode encode, Write write) {
    std::int64_t written = 0, filled = 0;
    auto flush = [&] {
      write(rows.offset + written, filled);
      written += filled;
      filled = 0;
    };
    generate([&](auto const&... values) {
      Check(written + filled < rows.local);
      encode(filled, values...);
      if (++filled == capacity)
        flush();
    });
    Check(written + filled == rows.local);
    if (filled)
      flush();
    for (std::int64_t i = (rows.local + capacity - 1) / capacity;
         i < (rows.maximum + capacity - 1) / capacity; ++i)
      flush();
  }

  void BeginField(FieldDescriptor const& field) {
    auto const& [name, type, components, lifetime, association] = field;
    Check(components == 1 || components == 3);
    if (m_write_xml) {
      m_grid << "<Attribute Name=\"" << name << "\" AttributeType=\""
             << (components == 3 ? "Vector" : "Scalar") << "\" Center=\""
             << (association == FieldAssociation::Cell ? "Cell" : "Node")
             << "\">";
    }
  }

public:
  using ScientificFile::ScientificFile;
  ~MeshFile() { Check(H5Pclose(m_create) >= 0); }
  MeshFile(MeshFile const&) = delete;
  MeshFile& operator=(MeshFile const&) = delete;
  MeshFile(std::string const& path, double time, int step,
           std::string const& grid, int first, FieldBuffer<double>& encoding)
      : ScientificFile(path, time, step, grid, first), m_encoding(&encoding) {}

  // Reuse floating-point storage across writes. Empty owners join all
  // collective rounds.
  template <class T, class Generate>
  void Array(std::string const& name, MeshRows const& rows, int components,
             hid_t type, Generate generate,
             FieldLifetime lifetime = FieldLifetime::Static) {
    hsize_t dims[] = {hsize_t(rows.total), hsize_t(components)};
    std::span<hsize_t const> shape{dims, components == 1 ? 1u : 2u};
    if (Writes(lifetime)) {
      Dataset dataset(*this, name, shape, type);
      FieldBuffer<T> temporary;
      auto* storage = &temporary;
      if constexpr (std::is_same_v<T, double>)
        if (m_encoding)
          storage = m_encoding;
      auto size =
          std::max<std::int64_t>(1, std::min(array_capacity, rows.local)) *
          components;
      auto* buffer = storage->ForWrite(size);
      Batches(
          rows, array_capacity, generate,
          [&](auto row, auto... values) {
            Check(sizeof...(values) == components);
            auto* dest = buffer + row * components;
            ((*dest++ = static_cast<T>(values)), ...);
          },
          [&](auto offset, auto n) { dataset.Write(offset, n, buffer); });
    }
    if (m_write_xml) {
      DataItem(name, type, lifetime, shape);
      m_grid << "\n";
    }
  }

  // Encode both columns from a single pass through borrowed sample batches.
  template <class Read>
  void MomentFields(GridFields const& fields, MeshRows const& rows,
                    Read const& next) {
    constexpr std::int64_t capacity = 65536;
    auto size = std::clamp<std::int64_t>(rows.local, 1, capacity);
    Check(m_encoding != nullptr);
    auto* rho = m_encoding->ForWrite(size * 4);
    auto* velocity = rho + size;
    auto open = [&](FieldDescriptor const& field, int components) {
      Check(field.components == components && field.type == H5T_NATIVE_DOUBLE &&
            field.lifetime == FieldLifetime::PerFrame);
      hsize_t dims[] = {hsize_t(rows.total), hsize_t(components)};
      std::span<hsize_t const> shape{dims, components == 1 ? 1u : 2u};
      BeginField(field);
      if (m_write_xml) {
        DataItem(field.name, field.type, field.lifetime, shape);
        m_grid << "\n</Attribute>\n";
      }
      return Dataset(*this, field.name, shape, field.type);
    };
    auto scalar = open(fields.density, 1);
    auto vector = open(fields.velocity, 3);
    Batches(
        rows, capacity,
        [&](auto emit) {
          for (auto batch = next(); !batch.empty(); batch = next())
            for (auto const& value : batch)
              emit(value);
        },
        [&](auto row, auto const& value) {
          GridFields::Density(value, [&](double r) { rho[row] = r; });
          GridFields::Velocity(value, [&](double x, double y, double z) {
            velocity[3 * row] = x;
            velocity[3 * row + 1] = y;
            velocity[3 * row + 2] = z;
          });
        },
        [&](auto offset, auto count) {
          scalar.Write(offset, count, rho);
          vector.Write(offset, count, velocity);
        });
  }

  template <class Generate>
  void Points(MeshRows const& rows, Generate generate) {
    if (m_write_xml)
      m_grid << "<Geometry GeometryType=\"XYZ\">";
    Array<double>("points", rows, 3, H5T_NATIVE_DOUBLE, generate);
    if (m_write_xml)
      m_grid << "</Geometry>\n";
  }

  template <class Generate>
  void Topology(MeshRows const& rows, std::int64_t cells, Generate generate) {
    if (m_write_xml) {
      m_grid << "<Topology TopologyType=\"Mixed\" NumberOfElements=\"" << cells
             << "\">";
    }
    Array<std::int64_t>("connectivity", rows, 1, H5T_NATIVE_INT64, generate);
    if (m_write_xml)
      m_grid << "</Topology>\n";
  }

  // Already contiguous in file order. Borrow the samples only until the
  // collective writes finish, including padding rounds with no local rows.
  void ScalarField(FieldDescriptor const& field, MeshRows const& rows,
                   std::span<double const> values) {
    Check(field.type == H5T_NATIVE_DOUBLE && field.components == 1 &&
          rows.local >= 0 && rows.local <= rows.maximum &&
          values.size() == std::size_t(rows.local));
    BeginField(field);
    hsize_t shape[] = {hsize_t(rows.total)};
    if (Writes(field.lifetime)) {
      Dataset dataset(*this, field.name, shape, field.type);
      double const empty = 0.;
      std::int64_t written = 0;
      for (auto remaining = rows.maximum; remaining > 0;
           remaining -= array_capacity) {
        auto n = std::min(rows.local - written, array_capacity);
        dataset.Write(rows.offset + written, n,
                      n ? values.data() + written : &empty);
        written += n;
      }
    }
    if (m_write_xml) {
      DataItem(field.name, field.type, field.lifetime, shape);
      m_grid << "\n</Attribute>\n";
    }
  }

  template <class Generate>
  void Field(FieldDescriptor const& field, MeshRows const& rows,
             Generate generate) {
    auto const& [name, type, components, lifetime, association] = field;
    BeginField(field);
    if (type == H5T_NATIVE_UINT8)
      Array<std::uint8_t>(name, rows, components, type, generate, lifetime);
    else if (type == H5T_NATIVE_INT32)
      Array<std::int32_t>(name, rows, components, type, generate, lifetime);
    else {
      Check(type == H5T_NATIVE_DOUBLE);
      Array<double>(name, rows, components, type, generate, lifetime);
    }
    if (m_write_xml)
      m_grid << "</Attribute>\n";
  }
};
} // namespace lbm3d
#endif
