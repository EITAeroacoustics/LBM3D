#ifndef LBM3D_MESH_FILE_H_
#define LBM3D_MESH_FILE_H_
#include "ScientificFile.H"
#include "MeshLayout.H"
#include <algorithm>
#include <vector>
#include <type_traits>
namespace lbm3d {
class MeshFile : public ScientificFile {
  std::vector<double>* m_encoding = nullptr;

public:
  using ScientificFile::ScientificFile;
  MeshFile(std::string const& path, double time, int step,
           std::string const& grid, int first, std::vector<double>& encoding)
      : ScientificFile(path, time, step, grid, first), m_encoding(&encoding) {}

  // Reuse floating-point storage across writes. Empty owners join all
  // collective rounds.
  template <class T, class Generate>
  void Array(std::string const& name, MeshRows const& rows, int components,
             hid_t type, Generate generate,
             FieldLifetime lifetime = FieldLifetime::Static) {
    if (Writes(lifetime)) {
      hsize_t dims[] = {hsize_t(rows.total), hsize_t(components)};
      auto space = H5Screate_simple(components == 1 ? 1 : 2, dims, nullptr);
      auto create = H5Pcreate(H5P_DATASET_CREATE);
      Check(space >= 0 && create >= 0 &&
            H5Pset_fill_time(create, H5D_FILL_TIME_NEVER) >= 0);
      auto dataset = H5Dcreate2(m_frame, name.c_str(), type, space, H5P_DEFAULT,
                                create, H5P_DEFAULT);
      Check(dataset >= 0 && H5Pclose(create) >= 0);
      constexpr std::int64_t capacity = 131072;
      auto const max_rows = rows.maximum;
      std::vector<T> temporary;
      auto* buffer = &temporary;
      if constexpr (std::is_same_v<T, double>)
        if (m_encoding)
          buffer = m_encoding;
      auto size = std::max<std::int64_t>(1, std::min(capacity, rows.local)) *
                  components;
      if (buffer->size() < size)
        buffer->resize(size);
      std::int64_t written = 0, filled = 0;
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
        Check(H5Dwrite(dataset, type, memory, space, m_archive.Transfer(),
                       buffer->data()) >= 0);
        Check(H5Sclose(memory) >= 0);
        written += filled;
        filled = 0;
      };
      generate([&](auto... values) {
        Check(sizeof...(values) == components && written + filled < rows.local);
        auto* dest = buffer->data() + filled * components;
        ((*dest++ = static_cast<T>(values)), ...);
        if (++filled == capacity)
          flush();
      });
      Check(written + filled == rows.local);
      if (filled)
        flush();
      for (std::int64_t i = (rows.local + capacity - 1) / capacity;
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
    m_grid << "\">" << m_data.filename().string() << ":/" << Prefix(lifetime)
           << name << "</DataItem>\n";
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
    Check(components == 1 || components == 3);
    m_grid << "<Attribute Name=\"" << name << "\" AttributeType=\""
           << (components == 3 ? "Vector" : "Scalar") << "\" Center=\""
           << (association == FieldAssociation::Cell ? "Cell" : "Node")
           << "\">";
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
