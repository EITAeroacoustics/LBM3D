#ifndef LBM3D_MESH_FILE_H_
#define LBM3D_MESH_FILE_H_
#include "FieldBuffer.H"
#include "ScientificFile.H"
#include "MeshLayout.H"
#include <algorithm>
#include <type_traits>
namespace lbm3d {
class MeshFile : public ScientificFile {
  FieldBuffer<double>* m_encoding = nullptr;

  class Dataset {
    MeshFile& file;
    hid_t space, dataset, type;
    int components;

  public:
    Dataset(MeshFile& owner, std::string const& name, MeshRows const& rows,
            int n, hid_t kind)
        : file(owner), type(kind), components(n) {
      hsize_t dims[] = {hsize_t(rows.total), hsize_t(components)};
      space = H5Screate_simple(components == 1 ? 1 : 2, dims, nullptr);
      auto create = H5Pcreate(H5P_DATASET_CREATE);
      file.Check(space >= 0 && create >= 0 &&
                 H5Pset_fill_time(create, H5D_FILL_TIME_NEVER) >= 0);
      dataset = H5Dcreate2(file.m_frame, name.c_str(), type, space, H5P_DEFAULT,
                           create, H5P_DEFAULT);
      file.Check(dataset >= 0 && H5Pclose(create) >= 0);
    }
    Dataset(Dataset const&) = delete;
    Dataset& operator=(Dataset const&) = delete;
    ~Dataset() { file.Check(H5Sclose(space) >= 0 && H5Dclose(dataset) >= 0); }
    void Write(std::int64_t offset, std::int64_t filled,
               void const* buffer) const {
      hsize_t start[] = {hsize_t(offset), 0},
              count[] = {hsize_t(filled), hsize_t(components)};
      hsize_t length = std::max<hsize_t>(1, count[0] * count[1]);
      auto memory = H5Screate_simple(1, &length, nullptr);
      file.Check(memory >= 0);
      if (filled)
        file.Check(H5Sselect_hyperslab(space, H5S_SELECT_SET, start, nullptr,
                                       count, nullptr) >= 0);
      else
        file.Check(H5Sselect_none(space) >= 0 && H5Sselect_none(memory) >= 0);
      file.Check(H5Dwrite(dataset, type, memory, space,
                          file.m_archive.Transfer(), buffer) >= 0);
      file.Check(H5Sclose(memory) >= 0);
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
    m_grid << "<Attribute Name=\"" << name << "\" AttributeType=\""
           << (components == 3 ? "Vector" : "Scalar") << "\" Center=\""
           << (association == FieldAssociation::Cell ? "Cell" : "Node")
           << "\">";
  }

  template <class T>
  void DataItem(std::string const& name, MeshRows const& rows, int components,
                hid_t type, FieldLifetime lifetime) {
    m_grid << "<DataItem Format=\"HDF\" NumberType=\""
           << (type == H5T_NATIVE_DOUBLE  ? "Float"
               : type == H5T_NATIVE_UINT8 ? "UInt"
                                          : "Int")
           << "\" Precision=\"" << sizeof(T) << "\" Dimensions=\""
           << rows.total;
    if (components > 1)
      m_grid << " " << components;
    m_grid << "\">" << m_data.filename().string() << ":/" << Prefix(lifetime)
           << name << "</DataItem>\n";
  }

public:
  using ScientificFile::ScientificFile;
  MeshFile(std::string const& path, double time, int step,
           std::string const& grid, int first, FieldBuffer<double>& encoding)
      : ScientificFile(path, time, step, grid, first), m_encoding(&encoding) {}

  // Reuse floating-point storage across writes. Empty owners join all
  // collective rounds.
  template <class T, class Generate>
  void Array(std::string const& name, MeshRows const& rows, int components,
             hid_t type, Generate generate,
             FieldLifetime lifetime = FieldLifetime::Static) {
    if (Writes(lifetime)) {
      Dataset dataset(*this, name, rows, components, type);
      constexpr std::int64_t capacity = 131072;
      FieldBuffer<T> temporary;
      auto* storage = &temporary;
      if constexpr (std::is_same_v<T, double>)
        if (m_encoding)
          storage = m_encoding;
      auto size = std::max<std::int64_t>(1, std::min(capacity, rows.local)) *
                  components;
      auto* buffer = storage->ForWrite(size);
      Batches(
          rows, capacity, generate,
          [&](auto row, auto... values) {
            Check(sizeof...(values) == components);
            auto* dest = buffer + row * components;
            ((*dest++ = static_cast<T>(values)), ...);
          },
          [&](auto offset, auto n) { dataset.Write(offset, n, buffer); });
    }
    DataItem<T>(name, rows, components, type, lifetime);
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
      BeginField(field);
      DataItem<double>(field.name, rows, field.components, field.type,
                       field.lifetime);
      m_grid << "</Attribute>\n";
      return Dataset(*this, field.name, rows, components, field.type);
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
    m_grid << "<Geometry GeometryType=\"XYZ\">";
    Array<double>("points", rows, 3, H5T_NATIVE_DOUBLE, generate);
    m_grid << "</Geometry>\n";
  }

  template <class Generate>
  void Topology(MeshRows const& rows, std::int64_t cells, Generate generate) {
    m_grid << "<Topology TopologyType=\"Mixed\" NumberOfElements=\"" << cells
           << "\">";
    Array<std::int64_t>("connectivity", rows, 1, H5T_NATIVE_INT64, generate);
    m_grid << "</Topology>\n";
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
    m_grid << "</Attribute>\n";
  }
};
} // namespace lbm3d
#endif
