#include "SamplePoints.H"
#include "PointGather.H"

#include <LBM3D.H>

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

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
        amrex::Real const offset =
            (point.requested[axis] - geometry.ProbLo(axis)) /
            geometry.CellSize(axis);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            offset >= 0.0 && offset < geometry.Domain().length(axis),
            "Sample point lies outside the physical domain at line " +
                std::to_string(reader.LineNumber()) + ": " + input_path);
      }
    }
  }
  amrex::ParallelDescriptor::Barrier();
}

namespace {

void WriteSamplePointBatch(std::vector<LBM3D const*> const& levels,
                           std::vector<PointLevel> const& grid,
                           PointBuffers& buffers,
                           std::vector<PointLocation> root_points,
                           std::ofstream& output, std::size_t point_offset,
                           OutputMask& mask) {
  auto distributed = DistributePoints(std::move(root_points), grid, mask,
                                      "Sample", point_offset);
  auto const& points = distributed.all;

  std::vector<DeviceCell> local_cells;
  PointGather gather;
  auto const batches = gather.Bind(levels, distributed, local_cells);
  amrex::Gpu::DeviceVector<DeviceCell> device_cells(local_cells.size());
  amrex::Gpu::DeviceVector<amrex::Real> device_values(4 * local_cells.size());
  if (!local_cells.empty()) {
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, local_cells.begin(),
                     local_cells.end(), device_cells.begin());
    amrex::Gpu::streamSynchronizeAll();
    for (int level = 0; level < levels.size(); ++level) {
      LaunchPointSampling(*levels[level], batches[level], device_cells.data(),
                          device_values.data(), 0,
                          static_cast<int>(local_cells.size()), 4,
                          {0, 1, 2, 3});
    }
    amrex::Gpu::streamSynchronize();
  }
  gather.Collect(buffers, device_values, 1, 4);
  for (int position = 0; position < points.size(); ++position) {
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
      output << ','
             << geometry.ProbLo(axis) +
                    (point.cell[axis] - geometry.Domain().smallEnd(axis) +
                     0.5) *
                        geometry.CellSize(axis);
    }
    for (auto value : gather.Values(buffers, position, 0))
      output << ',' << value;
    output << '\n';
  }
}

} // namespace

void WriteSamplePoints(std::vector<LBM3D const*> const& levels,
                       std::string const& input_path,
                       std::string const& output_path, OutputMask& mask) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!levels.empty(),
                                   "Sample points require a solver level.");
  int const rank = amrex::ParallelDescriptor::MyProc();
  int const root = amrex::ParallelDescriptor::IOProcessorNumber();
  MPI_Comm const communicator = amrex::ParallelDescriptor::Communicator();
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
  auto const grid = PointLevels(levels);
  PointBuffers buffers;
  std::size_t point_offset = 0;
  while (true) {
    std::vector<PointLocation> requested;
    if (rank == root) {
      requested = ReadPointBatch(*reader);
    }
    int batch_count = static_cast<int>(requested.size());
    BL_MPI_REQUIRE(MPI_Bcast(&batch_count, 1, MPI_INT, root, communicator));
    if (batch_count == 0) {
      break;
    }
    WriteSamplePointBatch(levels, grid, buffers, std::move(requested), output,
                          point_offset, mask);
    point_offset += batch_count;
  }
  if (rank == root) {
    output.close();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        output.good(), "Failed to write sample point output: " + output_path +
                           "; check free space and permissions.");
  }
}

} // namespace lbm3d
