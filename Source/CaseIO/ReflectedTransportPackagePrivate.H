#ifndef LBM3D_REFLECTED_TRANSPORT_PACKAGE_PRIVATE_H_
#define LBM3D_REFLECTED_TRANSPORT_PACKAGE_PRIVATE_H_

#include <ReflectedTransportData.H>

#include <filesystem>
#include <string>

namespace lbm3d::case_io::detail {

inline constexpr char const* transport_version = "LBM3D_REFLECTED_TRANSPORT_V1";
inline constexpr char const* unit_system = "dimensionless";

inline std::filesystem::path BoxPath(std::string const& directory, int level,
                                     int box_id) {
  return std::filesystem::path(directory) / "ReflectedTransport" /
         ("Level_" + std::to_string(level)) / ("Box_" + std::to_string(box_id));
}

void Add(TransportMoment& total, TransportMoment const& part);
double CellVolume(Point3 const& cell_size);
void CheckMoment(TransportMoment const& moment, Point3 const& cell_size,
                 double cell_volume);
CellIndex DirectTarget(CellIndex const& source, int q);
bool ReflectedTargetInReach(CellIndex const& source, int q,
                            CellIndex const& target);
void CheckSource(TransportSourceData const& source, Point3 const& cell_size);
void Canonicalize(ReflectedTransportBoxData& box);

} // namespace lbm3d::case_io::detail

#endif
