#ifndef LBM3D_MESH_FILE_H_
#define LBM3D_MESH_FILE_H_
#include "FieldBuffer.H"
#include "ScientificFile.H"
#include "MeshLayout.H"
#include <algorithm>
#include <type_traits>
namespace lbm3d {
class MeshFile : public ScientificFile {
  static constexpr std::int64_t array_capacity = mesh_array_capacity;
  FieldBuffer<double>* m_encoding = nullptr;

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
  MeshFile(MeshFile const&) = delete;
  MeshFile& operator=(MeshFile const&) = delete;
  MeshFile(std::string const& path, double time, int step,
           std::string const& grid, int first, FieldBuffer<double>& encoding)
      : ScientificFile(path, time, step, grid, first), m_encoding(&encoding) {}

  // Reuse floating-point storage across writes. Empty owners join all
  // collective rounds.
  template <class T, class Generate>
  void Array(std::string const& name, MeshRows const& rows, int components,
             series::Scalar type, Generate generate,
             FieldLifetime lifetime = FieldLifetime::Static) {
    Dimension dims[] = {Dimension(rows.total), Dimension(components)};
    std::span<Dimension const> shape{dims, components == 1 ? 1u : 2u};
    if (Writes(lifetime)) {
      series::Dataset dataset;
      dataset.Create(m_archive, m_frame, name.c_str(), type, shape);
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
          [&](auto offset, auto n) { dataset.WriteRows(offset, n, buffer); });
      dataset.Close();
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
    auto open = [&](series::Dataset& dataset, FieldDescriptor const& field,
                    int components) {
      Check(field.components == components &&
            field.type == series::Scalar::Float64 &&
            field.lifetime == FieldLifetime::PerFrame);
      Dimension dims[] = {Dimension(rows.total), Dimension(components)};
      std::span<Dimension const> shape{dims, components == 1 ? 1u : 2u};
      BeginField(field);
      if (m_write_xml) {
        DataItem(field.name, field.type, field.lifetime, shape);
        m_grid << "\n</Attribute>\n";
      }
      dataset.Create(m_archive, m_frame, field.name, field.type, shape);
    };
    series::Dataset scalar, vector;
    open(scalar, fields.density, 1);
    open(vector, fields.velocity, 3);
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
          scalar.WriteRows(offset, count, rho);
          vector.WriteRows(offset, count, velocity);
        });
    vector.Close();
    scalar.Close();
  }

  template <class Generate>
  void Points(MeshRows const& rows, Generate generate) {
    if (m_write_xml)
      m_grid << "<Geometry GeometryType=\"XYZ\">";
    Array<double>("points", rows, 3, series::Scalar::Float64, generate);
    if (m_write_xml)
      m_grid << "</Geometry>\n";
  }

  template <class Generate>
  void Topology(MeshRows const& rows, std::int64_t cells, Generate generate) {
    if (m_write_xml) {
      m_grid << "<Topology TopologyType=\"Mixed\" NumberOfElements=\"" << cells
             << "\">";
    }
    Array<std::int64_t>("connectivity", rows, 1, series::Scalar::Int64,
                        generate);
    if (m_write_xml)
      m_grid << "</Topology>\n";
  }

  // Already contiguous in file order. Borrow the samples only until the
  // collective writes finish, including padding rounds with no local rows.
  void ScalarField(FieldDescriptor const& field, MeshRows const& rows,
                   std::span<double const> values) {
    Check(field.type == series::Scalar::Float64 && field.components == 1 &&
          rows.local >= 0 && rows.local <= rows.maximum &&
          values.size() == std::size_t(rows.local));
    BeginField(field);
    Dimension shape[] = {Dimension(rows.total)};
    if (Writes(field.lifetime)) {
      series::Dataset dataset;
      dataset.Create(m_archive, m_frame, field.name, field.type, shape);
      double const empty = 0.;
      std::int64_t written = 0;
      for (auto remaining = rows.maximum; remaining > 0;
           remaining -= array_capacity) {
        auto n = std::min(rows.local - written, array_capacity);
        dataset.WriteRows(rows.offset + written, n,
                          n ? values.data() + written : &empty);
        written += n;
      }
      dataset.Close();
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
    if (type == series::Scalar::UInt8)
      Array<std::uint8_t>(name, rows, components, type, generate, lifetime);
    else if (type == series::Scalar::Int32)
      Array<std::int32_t>(name, rows, components, type, generate, lifetime);
    else {
      Check(type == series::Scalar::Float64);
      Array<double>(name, rows, components, type, generate, lifetime);
    }
    if (m_write_xml)
      m_grid << "</Attribute>\n";
  }
};
} // namespace lbm3d
#endif
