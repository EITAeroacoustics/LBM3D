#include "SamplePoints.H"
#include "PointGather.H"

#include <LBM3D.H>

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <memory>
#include <utility>
#include <vector>

namespace lbm3d {

using namespace sample_point_detail;

void ValidateSamplePointsInput(std::string const& input_path,
                               amrex::Geometry const& geometry) {
  if (amrex::ParallelDescriptor::IOProcessor()) {
    PointCsvReader reader(input_path);
    PointLocation point;
    while (reader.Next(point)) {
      for (int axis = 0; axis < 3; ++axis) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            ContainsCoordinate(geometry, axis, point.requested[axis]),
            "Sample point lies outside the physical domain at line " +
                std::to_string(reader.LineNumber()) + ": " + input_path);
      }
    }
  }
  amrex::ParallelDescriptor::Barrier();
}

namespace {

void WriteSamplePointBatch(std::vector<LBM3D const*> const& levels,
                           PointBuffers& buffers,
                           amrex::Gpu::DeviceVector<amrex::Real>& device_values,
                           std::vector<PointLocation> const& points,
                           PointGather const& gather, std::ofstream& output,
                           std::size_t point_offset,
                           std::string const& output_path) {
  auto const size = PointBuffers::Elements(gather.LocalCount(), 1, 4);
  if (size > device_values.size()) {
    device_values.clear();
    device_values.resize(size, amrex::GrowthStrategy::Exact);
  }
  if (gather.LocalCount()) {
    amrex::Gpu::streamSynchronizeAll();
    gather.Launch(levels, {device_values.data(), 4, {0, 1, 2, 3}});
    amrex::Gpu::streamSynchronize();
  }
  PointGather::Drain drain;
  gather.Collect(drain, buffers, device_values, 1, 4);
  for (int position = 0; position < points.size(); ++position) {
    auto const values = gather.Values(drain, buffers, position, 0, {0, 1, 2, 3},
                                      levels.front()->Step(), point_offset);
    if (values.empty())
      break;
    auto const& point = points[position];
    auto const& geometry = levels[point.level]->DomainGeometry();
    output << point_offset + position;
    for (amrex::Real coordinate : point.requested) {
      output << ',' << coordinate;
    }
    output << ',' << point.level;
    for (int index : point.cell) {
      output << ',' << index;
    }
    for (int axis = 0; axis < 3; ++axis) {
      int const relative = point.cell[axis] - geometry.Domain().smallEnd(axis);
      output << ',' << geometry.CellCenter(relative, axis);
    }
    for (auto value : values)
      output << ',' << value;
    output << '\n';
  }
  drain.Check(output_path);
}

} // namespace

void ValidateLinearSamplePoints(std::string const& path,
                                std::vector<PointLevel> const& levels,
                                OutputMask& mask) {
  namespace pd = amrex::ParallelDescriptor;
  std::unique_ptr<PointCsvReader> reader;
  if (pd::IOProcessor())
    reader = std::make_unique<PointCsvReader>(path);
  std::size_t offset = 0;
  while (true) {
    std::vector<PointLocation> requested;
    if (reader)
      requested = ReadPointBatch(*reader);
    int count = int(requested.size());
    pd::Bcast(&count, 1, pd::IOProcessorNumber());
    if (!count)
      break;
    DistributePoints(std::move(requested), levels, mask, "Sample", offset,
                     PointMode::CheckLinear);
    offset += count;
  }
}

void WriteSamplePoints(std::vector<LBM3D const*> const& levels,
                       std::string const& input_path,
                       std::string const& output_path, OutputMask& mask,
                       PointPlan const* plan, bool linear) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!levels.empty(),
                                   "Sample points require a solver level.");
  int const rank = amrex::ParallelDescriptor::MyProc();
  int const root = amrex::ParallelDescriptor::IOProcessorNumber();
  std::unique_ptr<PointCsvReader> reader;
  std::ofstream output;
  if (rank == root) {
    reader = std::make_unique<PointCsvReader>(input_path);
    output.open(output_path);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        output.good(), "Cannot open sample point output: " + output_path +
                           "; check the directory and permissions.");
    output << "point,x,y,z,level,i,j,k,cell_x,cell_y,cell_z,rho,ux,uy,uz\n"
           << std::setprecision(17);
  }
  std::vector<PointLevel> grid;
  PointBuffers buffers;
  amrex::Gpu::DeviceVector<amrex::Real> device_values;
  std::size_t point_offset = 0;
  while (true) {
    std::vector<PointLocation> requested;
    if (rank == root) {
      requested = ReadPointBatch(*reader);
    }
    int batch_count = static_cast<int>(requested.size());
    // A negative count tells all ranks to borrow the probe layout. Compare
    // the current CSV in order, including signed zeros. Later batches always
    // follow the streaming path, even when an exact first batch was reused.
    if (rank == root && !point_offset && plan && plan->linear == linear &&
        std::equal(requested.begin(), requested.end(),
                   plan->all_points->begin(), plan->all_points->end(),
                   [](PointLocation const& a, PointLocation const& b) {
                     return std::memcmp(a.requested.data(), b.requested.data(),
                                        3 * sizeof(amrex::Real)) == 0;
                   }))
      batch_count = -batch_count;
    amrex::ParallelDescriptor::Bcast(&batch_count, 1, root);
    if (batch_count == 0) {
      break;
    }
    if (batch_count < 0) {
      WriteSamplePointBatch(levels, buffers, device_values, *plan->all_points,
                            plan->gather, output, point_offset, output_path);
    } else {
      if (grid.empty())
        grid = PointLevels(levels);
      auto distributed = DistributePoints(
          std::move(requested), grid, mask, "Sample", point_offset,
          linear ? PointMode::Linear : PointMode::Cell);
      PointGather gather;
      gather.Bind(levels, distributed);
      WriteSamplePointBatch(levels, buffers, device_values, *distributed.all,
                            gather, output, point_offset, output_path);
    }
    point_offset += std::abs(batch_count);
  }
  if (rank == root) {
    output.close();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        output.good(), "Failed to write sample point output: " + output_path +
                           "; check free space and permissions.");
  }
}

} // namespace lbm3d
