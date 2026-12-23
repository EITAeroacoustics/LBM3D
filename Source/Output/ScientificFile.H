#ifndef LBM3D_SCIENTIFIC_FILE_H_
#define LBM3D_SCIENTIFIC_FILE_H_
#include "StagedTextFile.H"
#include "ParallelSeries.H"
#include <AMReX_ParallelDescriptor.H>
#include <hdf5.h>
#include <filesystem>
#include <iomanip>
#include <span>
#include <string>
#include <string_view>

namespace lbm3d {
enum class FieldLifetime { Static, PerFrame };
enum class FieldAssociation { Cell, Node };
struct FieldDescriptor {
  char const* name;
  hid_t type;
  int components;
  FieldLifetime lifetime;
  FieldAssociation association = FieldAssociation::Cell;
};

// Plane and volume sample the same AMReX cell fields. Keep the schema
// independent of storage order and any open HDF5 dataset handles.
struct GridFields {
  FieldDescriptor density{"rho", H5T_NATIVE_DOUBLE, 1, FieldLifetime::PerFrame};
  FieldDescriptor velocity{"velocity", H5T_NATIVE_DOUBLE, 3,
                           FieldLifetime::PerFrame};
  FieldDescriptor fraction{"fluid_fraction", H5T_NATIVE_DOUBLE, 1,
                           FieldLifetime::Static};
  FieldDescriptor kind{"cell_kind", H5T_NATIVE_UINT8, 1, FieldLifetime::Static};
  FieldDescriptor valid{"fluid_valid", H5T_NATIVE_UINT8, 1,
                        FieldLifetime::Static};
  FieldDescriptor level{"refinement_level", H5T_NATIVE_INT32, 1,
                        FieldLifetime::Static};
  FieldDescriptor width{"cell_width", H5T_NATIVE_DOUBLE, 1,
                        FieldLifetime::Static};

  // Select one column at a time from a cell. Each layout controls traversal,
  // masking and file order, but neither reinterprets the physical moments.
  static constexpr auto Density = [](auto const& m, auto emit) { emit(m.rho); };
  static constexpr auto Velocity = [](auto const& m, auto emit) {
    emit(m.ux, m.uy, m.uz);
  };
  static constexpr auto Fraction = [](auto const& mask, auto emit) {
    emit(mask.fraction);
  };
  static constexpr auto Kind = [](auto const& mask, auto emit) {
    emit(mask.kind);
  };
  static constexpr auto Valid = [](auto const& mask, auto emit) {
    emit(mask.kind >= 2);
  };
  static constexpr auto Level = [](int lev, auto const&, auto emit) {
    emit(lev);
  };
  static constexpr auto Width = [](int, auto const& geometry, auto emit) {
    emit(geometry.CellSize(0));
  };
};

class ScientificFile {
  static constexpr char xml_header[] =
      "<?xml version=\"1.0\"?>\n<Xdmf Version=\"3.0\"><Domain>\n";
  static constexpr char series_grid[] =
      "<Grid Name=\"Snapshot\" GridType=\"Collection\" "
      "CollectionType=\"Temporal\">";
  static constexpr char frame_end[] = "</Grid>\n";
  static constexpr char xml_end[] = "</Domain></Xdmf>\n";
  static bool ResumeSeries(StagedTextFile& text, std::string const& path,
                           StagedTextFile::Snapshot const& index) {
    return text.Resume(path, std::string(xml_header) + series_grid, frame_end,
                       &index);
  }
  StagedTextFile m_text;
  StagedTextFile::Snapshot& m_index;

protected:
  std::filesystem::path m_xml, m_data;
  series::File m_archive;
  hid_t m_frame;
  bool m_series, m_append;
  std::string m_prefix, m_static_prefix;
  bool Writes(FieldLifetime lifetime) const {
    return !m_append || lifetime == FieldLifetime::PerFrame;
  }
  std::string const& Prefix(FieldLifetime lifetime) const {
    return lifetime == FieldLifetime::PerFrame ? m_prefix : m_static_prefix;
  }
  std::ostream& m_grid = m_text.Stream();
  void Check(bool ok) const {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ok, "Parallel scientific output failed: " +
                                             m_data.string());
  }

  hid_t DatasetProperties() const {
    auto create = H5Pcreate(H5P_DATASET_CREATE);
    Check(create >= 0 && H5Pset_fill_time(create, H5D_FILL_TIME_NEVER) >= 0);
    return create;
  }

  // The layout owns both handles. Mesh batches reuse the file space while
  // volume batches build independent unions of tile selections.
  hid_t CreateDataset(hid_t group, char const* name, hid_t type,
                      std::span<hsize_t const> shape, hid_t create,
                      hid_t& space) const {
    space = H5Screate_simple(int(shape.size()), shape.data(), nullptr);
    Check(space >= 0);
    auto dataset =
        H5Dcreate2(group, name, type, space, H5P_DEFAULT, create, H5P_DEFAULT);
    Check(dataset >= 0);
    return dataset;
  }

  void DataItem(std::string_view name, hid_t type, FieldLifetime lifetime,
                std::span<hsize_t const> shape, std::string_view group = {}) {
    m_grid << "<DataItem Format=\"HDF\" NumberType=\""
           << (type == H5T_NATIVE_DOUBLE  ? "Float"
               : type == H5T_NATIVE_UINT8 ? "UInt"
                                          : "Int")
           << "\" Precision=\"" << H5Tget_size(type) << "\" Dimensions=\""
           << shape.front();
    for (auto n : shape.subspan(1))
      m_grid << " " << n;
    m_grid << "\">" << m_data.filename().string() << ":/" << Prefix(lifetime);
    if (!group.empty())
      m_grid << group << "/";
    m_grid << name << "</DataItem>";
  }

public:
  ScientificFile(std::string const& path, double time, int step,
                 std::string const& grid, int first_step,
                 StagedTextFile::Snapshot& index)
      : m_index(index), m_xml(path + ".xdmf"), m_data(path + ".h5"),
        m_series(first_step >= 0), m_append(m_series && step != first_step) {
    if (m_append) {
      // Reject a replaced or rolled-back index before extending the archive.
      auto const tmp = m_xml.string() + ".tmp";
      int failed = amrex::ParallelDescriptor::IOProcessor() &&
                   !ResumeSeries(m_text, tmp, m_index);
      amrex::ParallelDescriptor::ReduceIntMax(failed);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          !failed, "Cannot resume XDMF staging file: " + tmp);
      m_archive.Append(m_data.string());
    } else
      m_archive.Create(m_data.string());
    auto m_file = m_archive.Id();
    if (!m_append)
      Attribute(m_file, "layout_version", H5T_NATIVE_INT, m_series ? 3 : 2);
    m_frame = m_file;
    if (m_series) {
      auto group = "Step_" + std::to_string(step);
      m_prefix = group + "/";
      m_static_prefix = "Step_" + std::to_string(first_step) + "/";
      m_frame = H5Gcreate2(m_file, group.c_str(), H5P_DEFAULT, H5P_DEFAULT,
                           H5P_DEFAULT);
      Check(m_frame >= 0);
    }
    Attribute(m_frame, "coarse_step", H5T_NATIVE_INT, step);
    Attribute(m_frame, "time", H5T_NATIVE_DOUBLE, time);
    if (amrex::ParallelDescriptor::IOProcessor()) {
      m_grid << std::setprecision(17);
      if (!m_append) {
        auto const tmp = m_xml.string() + ".tmp";
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            m_text.Create(tmp), "Cannot open XDMF staging file: " + tmp);
        m_grid << xml_header;
        if (m_series || grid == "Volume")
          m_grid << series_grid;
      }
      m_grid << "<Grid Name=\"" << grid << "\" ";
      if (grid == "Volume")
        m_grid << "GridType=\"Collection\" CollectionType=\"Spatial\">";
      else
        m_grid << "GridType=\"Uniform\">";
      m_grid << "<Time Value=\"" << time << "\"/>\n";
    }
  }

  template <class T>
  void Attribute(hid_t object, char const* name, hid_t type, T value) {
    auto space = H5Screate(H5S_SCALAR);
    auto attr = H5Acreate2(object, name, type, space, H5P_DEFAULT, H5P_DEFAULT);
    Check(space >= 0 && attr >= 0 && H5Awrite(attr, type, &value) >= 0 &&
          H5Aclose(attr) >= 0 && H5Sclose(space) >= 0);
  }

  void Publish() {
    int failed = m_series && H5Gclose(m_frame) < 0;
    m_archive.End();
    amrex::ParallelDescriptor::ReduceIntMax(failed);
    Check(!failed);
    if (amrex::ParallelDescriptor::IOProcessor()) {
      m_grid << frame_end;
      if (!m_series)
        m_grid << xml_end;
      failed = m_series ? !m_text.Finish({}, &m_index)
                        : !m_text.Finish(m_xml.string());
    }
    amrex::ParallelDescriptor::ReduceIntMax(failed);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!failed, "Cannot publish XDMF output: " +
                                                  m_xml.string());
  }

  static bool FinishSeries(std::string const& path,
                           StagedTextFile::Snapshot const& index) {
    auto const xml = path + ".xdmf";
    StagedTextFile text;
    if (!ResumeSeries(text, xml + ".tmp", index))
      return false;
    text.Stream() << frame_end << xml_end;
    return text.Finish(xml);
  }
};
} // namespace lbm3d
#endif
