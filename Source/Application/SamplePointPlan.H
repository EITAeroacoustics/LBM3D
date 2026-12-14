#ifndef LBM3D_SAMPLE_POINT_PLAN_H_
#define LBM3D_SAMPLE_POINT_PLAN_H_

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_REAL.H>

#include <array>
#include <cstddef>
#include <fstream>
#include <string>
#include <vector>

namespace lbm3d {
class LBM3D;
class OutputMask;

namespace sample_point_detail {

// Lightweight AMReX handles are available before GPU state allocation.
struct PointLevel {
  amrex::Geometry geometry;
  amrex::BoxArray boxes;
  amrex::DistributionMapping mapping;
};
std::vector<PointLevel> PointLevels(std::vector<LBM3D const*> const& levels);

struct PointLocation {
  std::array<amrex::Real, 3> requested;
  std::array<int, 3> cell{};
  int level = -1;
  int box = -1;
};

struct OwnedPoint {
  std::array<int, 3> cell;
  int level;
  int box;
  int position;
};

struct DistributedPoints {
  std::vector<PointLocation> all;
  std::vector<OwnedPoint> local;
};

struct DeviceCell {
  int i;
  int j;
  int k;
};

struct BoxBatch {
  int box;
  int local_box;
  int first = 0;
  int count = 0;
};

constexpr std::size_t sample_points_per_batch = 65536;

class PointCsvReader {
public:
  explicit PointCsvReader(
      std::string const& path,
      std::string parameter_name = "lbm3d.sample_points_input");

  bool Next(PointLocation& point);

  std::size_t LineNumber() const { return m_line_number; }

private:
  std::ifstream m_input;
  std::string m_path;
  std::string m_line;
  std::size_t m_line_number = 1;
  std::size_t m_point_count = 0;
};

std::vector<PointLocation> ReadPointBatch(PointCsvReader& reader);
DistributedPoints DistributePoints(std::vector<PointLocation> root_points,
                                   std::vector<PointLevel> const& levels,
                                   OutputMask& mask, std::string const& label,
                                   std::size_t point_offset = 0);
DistributedPoints ReadProbeGroup(std::string const& path,
                                 std::string const& name,
                                 std::vector<PointLevel> const& levels,
                                 OutputMask& mask);
// One batch per nonempty owned box. Positions restore the CSV order.
std::vector<std::vector<BoxBatch>>
BuildPointBatches(std::vector<LBM3D const*> const& levels,
                  std::vector<OwnedPoint> owned, std::vector<DeviceCell>& cells,
                  std::vector<int>& positions);
void LaunchPointSampling(LBM3D const& solver,
                         std::vector<BoxBatch> const& batches,
                         DeviceCell const* cells, amrex::Real* values, int slot,
                         int local_point_count, int field_count,
                         amrex::GpuArray<int, 4> fields);

} // namespace sample_point_detail
} // namespace lbm3d

#endif
