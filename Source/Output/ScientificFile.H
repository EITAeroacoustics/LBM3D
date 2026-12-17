#ifndef LBM3D_SCIENTIFIC_FILE_H_
#define LBM3D_SCIENTIFIC_FILE_H_
#include "StagedTextFile.H"
#include <AMReX_ParallelDescriptor.H>
#include <hdf5.h>
#include <filesystem>
#include <iomanip>
#include <string>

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
class ScientificFile {
  static constexpr char xml_header[] =
      "<?xml version=\"1.0\"?>\n<Xdmf Version=\"3.0\"><Domain>\n";
  static constexpr char series_grid[] =
      "<Grid Name=\"Snapshot\" GridType=\"Collection\" "
      "CollectionType=\"Temporal\">";
  static constexpr char frame_end[] = "</Grid>\n";
  static constexpr char xml_end[] = "</Domain></Xdmf>\n";
  static bool ResumeSeries(StagedTextFile& text, std::string const& path) {
    return text.Resume(path, std::string(xml_header) + series_grid, frame_end);
  }
  StagedTextFile m_text;

protected:
  std::filesystem::path m_xml, m_data;
  hid_t m_file, m_transfer, m_frame;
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

public:
  ScientificFile(std::string const& path, double time, int step,
                 std::string const& grid, int first_step)
      : m_xml(path + ".xdmf"), m_data(path + ".h5"), m_series(first_step >= 0),
        m_append(m_series && step != first_step) {
    auto access = H5Pcreate(H5P_FILE_ACCESS);
    Check(access >= 0 &&
          H5Pset_fapl_mpio(access, amrex::ParallelDescriptor::Communicator(),
                           MPI_INFO_NULL) >= 0);
    m_file = m_append
                 ? H5Fopen(m_data.c_str(), H5F_ACC_RDWR, access)
                 : H5Fcreate(m_data.c_str(), H5F_ACC_EXCL, H5P_DEFAULT, access);
    Check(m_file >= 0 && H5Pclose(access) >= 0);
    m_transfer = H5Pcreate(H5P_DATASET_XFER);
    Check(m_transfer >= 0 &&
          H5Pset_dxpl_mpio(m_transfer, H5FD_MPIO_COLLECTIVE) >= 0);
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
      auto tmp = m_xml.string() + ".tmp";
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_append ? ResumeSeries(m_text, tmp)
                                                : m_text.Create(tmp),
                                       "Cannot open XDMF staging file: " + tmp);
      m_grid << std::setprecision(17);
      if (!m_append) {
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
    failed |= H5Pclose(m_transfer) < 0;
    failed |= H5Fflush(m_file, H5F_SCOPE_GLOBAL) < 0;
    failed |= H5Fclose(m_file) < 0;
    amrex::ParallelDescriptor::ReduceIntMax(failed);
    Check(!failed);
    if (amrex::ParallelDescriptor::IOProcessor()) {
      m_grid << frame_end;
      if (!m_series)
        m_grid << xml_end;
      failed = !m_text.Finish(m_series ? std::string{} : m_xml.string());
    }
    amrex::ParallelDescriptor::ReduceIntMax(failed);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!failed, "Cannot publish XDMF output: " +
                                                  m_xml.string());
  }

  static bool FinishSeries(std::string const& path) {
    auto const xml = path + ".xdmf";
    StagedTextFile text;
    if (!ResumeSeries(text, xml + ".tmp"))
      return false;
    text.Stream() << frame_end << xml_end;
    return text.Finish(xml);
  }
};
} // namespace lbm3d
#endif
