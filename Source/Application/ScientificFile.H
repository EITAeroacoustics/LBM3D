#ifndef LBM3D_SCIENTIFIC_FILE_H_
#define LBM3D_SCIENTIFIC_FILE_H_
#include <AMReX_ParallelDescriptor.H>
#ifdef AMREX_USE_HDF5
#include <hdf5.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <string>

namespace lbm3d {
class ScientificFile {
protected:
  std::filesystem::path m_xml, m_data;
  hid_t m_file, m_transfer, m_frame;
  bool m_series, m_append;
  std::string m_prefix, m_static_prefix;
  static bool Dynamic(std::string const& name) {
    return name == "rho" || name == "velocity";
  }
  std::string const& Prefix(std::string const& name) const {
    return Dynamic(name) ? m_prefix : m_static_prefix;
  }
  std::ofstream m_grid;
  void Check(bool ok) const {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ok, "Parallel scientific output failed: " +
                                             m_data.string());
  }

public:
  ScientificFile(std::string const& path, double time, int step,
                 std::string const& grid, int first_step)
      : m_xml(std::filesystem::path(path).replace_extension(".xdmf")),
        m_data(std::filesystem::path(path).replace_extension(".h5")),
        m_series(first_step >= 0), m_append(m_series && step != first_step) {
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
      if (m_append)
        Check(std::filesystem::is_regular_file(tmp) &&
              !std::filesystem::is_symlink(tmp));
      m_grid.open(tmp, m_append ? std::ios::app : std::ios::trunc);
      Check(bool(m_grid));
      m_grid << std::setprecision(17);
      if (!m_append) {
        m_grid << "<?xml version=\"1.0\"?>\n<Xdmf Version=\"3.0\"><Domain>\n";
        if (m_series || grid == "Volume")
          m_grid << "<Grid Name=\"Snapshot\" GridType=\"Collection\" "
                    "CollectionType=\"Temporal\">";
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
      auto tmp = m_xml.string() + ".tmp";
      m_grid << "</Grid>\n";
      if (!m_series)
        m_grid << "</Domain></Xdmf>\n";
      m_grid.close();
      std::error_code error;
      if (m_grid && !m_series)
        std::filesystem::rename(tmp, m_xml, error);
      failed = !m_grid || bool(error);
    }
    amrex::ParallelDescriptor::ReduceIntMax(failed);
    Check(!failed);
  }
};
} // namespace lbm3d
#endif
#endif
