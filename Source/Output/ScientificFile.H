#ifndef LBM3D_SCIENTIFIC_FILE_H_
#define LBM3D_SCIENTIFIC_FILE_H_
#include "StagedTextFile.H"
#include <ParallelSeries.H>
#include <AMReX_ParallelDescriptor.H>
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
  series::Scalar type;
  int components;
  FieldLifetime lifetime;
  FieldAssociation association = FieldAssociation::Cell;
};

// Plane and volume sample the same AMReX cell fields. Keep the schema
// independent of storage order and any open HDF5 dataset handles.
struct GridFields {
  FieldDescriptor density{"rho", series::Scalar::Float64, 1,
                          FieldLifetime::PerFrame};
  FieldDescriptor velocity{"velocity", series::Scalar::Float64, 3,
                           FieldLifetime::PerFrame};
  FieldDescriptor fraction{"fluid_fraction", series::Scalar::Float64, 1,
                           FieldLifetime::Static};
  FieldDescriptor kind{"cell_kind", series::Scalar::UInt8, 1,
                       FieldLifetime::Static};
  FieldDescriptor valid{"fluid_valid", series::Scalar::UInt8, 1,
                        FieldLifetime::Static};
  FieldDescriptor level{"refinement_level", series::Scalar::Int32, 1,
                        FieldLifetime::Static};
  FieldDescriptor width{"cell_width", series::Scalar::Float64, 1,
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
  static bool ResumeSeries(StagedTextFile& text, std::string const& path) {
    return text.Resume(path, std::string(xml_header) + series_grid, frame_end);
  }
  StagedTextFile m_text;

protected:
  using Dimension = series::Dimension;
  std::filesystem::path m_xml, m_data;
  series::File m_archive;
  series::Location m_frame;
  bool m_series, m_append;
  std::string m_prefix, m_static_prefix;
  bool Writes(FieldLifetime lifetime) const {
    return !m_append || lifetime == FieldLifetime::PerFrame;
  }
  std::string const& Prefix(FieldLifetime lifetime) const {
    return lifetime == FieldLifetime::PerFrame ? m_prefix : m_static_prefix;
  }
  bool const m_write_xml = amrex::ParallelDescriptor::IOProcessor();
  std::ostream& m_grid = m_text.Stream();
  void Check(bool ok) const {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ok, "Parallel scientific output failed: " +
                                             m_data.string());
  }

  void DataItem(std::string_view name, series::Scalar type,
                FieldLifetime lifetime, std::span<Dimension const> shape,
                std::string_view group = {}) {
    bool const unsigned_type =
        type == series::Scalar::UInt8 || type == series::Scalar::UInt64;
    auto const number = type == series::Scalar::Float64 ? "Float"
                        : unsigned_type                 ? "UInt"
                                                        : "Int";
    m_grid << "<DataItem Format=\"HDF\" NumberType=\"" << number
           << "\" Precision=\"" << series::Width(type) << "\" Dimensions=\""
           << shape.front();
    for (auto n : shape.subspan(1))
      m_grid << " " << n;
    m_grid << "\">" << Prefix(lifetime);
    if (!group.empty())
      m_grid << group << "/";
    m_grid << name << "</DataItem>";
  }

public:
  ScientificFile(std::string const& path, double time, int step,
                 std::string const& grid, int first_step)
      : m_xml(path + ".xdmf"), m_data(path + ".h5"), m_series(first_step >= 0),
        m_append(m_series && step != first_step) {
    if (m_append)
      m_archive.Append(m_data.string());
    else
      m_archive.Create(m_data.string());
    auto const root = m_archive.Root();
    if (!m_append)
      Check(series::WriteScalar(root, "layout_version", m_series ? 3 : 2));
    m_frame = root;
    if (m_write_xml)
      m_prefix = m_static_prefix = m_data.filename().string() + ":/";
    if (m_series) {
      auto group = "Step_" + std::to_string(step);
      if (m_write_xml) {
        m_prefix += group + "/";
        m_static_prefix += "Step_" + std::to_string(first_step) + "/";
      }
      m_frame = series::OpenGroup(root, group, true);
    }
    Check(series::WriteScalar(m_frame, "coarse_step", step));
    Check(series::WriteScalar(m_frame, "time", time));
    if (m_write_xml) {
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

  void Publish() {
    int failed = m_series && !series::CloseGroup(m_frame);
    amrex::ParallelDescriptor::ReduceIntMax(failed);
    Check(!failed);
    m_archive.EndFrame();
    if (m_write_xml) {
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
