#include "SamplePoints.H"

#include <LBM3D.H>
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <vector>

namespace lbm3d {
namespace {

struct PointLocation {
  std::array<amrex::Real, 3> requested;
  std::array<int, 3> cell{};
  int level = -1;
  int box = -1;
};

struct DeviceCell {
  int i;
  int j;
  int k;
};

struct BoxBatch {
  int first = 0;
  int count = 0;
};

template <typename OnPoint>
void ForEachPoint(std::istream& input, std::string const& path,
                  OnPoint on_point) {
  std::string line;
  std::getline(input, line);
  if (!line.empty() && line.back() == '\r') {
    line.pop_back();
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      line == "x,y,z", "Sample point CSV must begin with x,y,z: " + path);
  std::size_t line_number = 1;
  std::size_t point_count = 0;
  while (std::getline(input, line)) {
    ++line_number;
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line.empty()) {
      continue;
    }
    std::array<amrex::Real, 3> requested{};
    char first_comma = 0;
    char second_comma = 0;
    std::istringstream row{line};
    bool const parsed =
        static_cast<bool>(row >> requested[0] >> first_comma >> requested[1] >>
                          second_comma >> requested[2]);
    row >> std::ws;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        parsed && first_comma == ',' && second_comma == ',' && row.eof() &&
            std::isfinite(requested[0]) && std::isfinite(requested[1]) &&
            std::isfinite(requested[2]),
        "Sample point CSV contains an invalid coordinate row at line " +
            std::to_string(line_number) + ": " + path);
    on_point(requested, line_number);
    ++point_count;
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      point_count > 0, "Sample point CSV has no coordinates: " + path);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      point_count <=
          static_cast<std::size_t>(std::numeric_limits<int>::max() / 4),
      "Sample point count exceeds the MPI count limit.");
}

std::vector<PointLocation> ReadPoints(std::string const& path) {
  amrex::Vector<char> buffer;
  amrex::ParallelDescriptor::ReadAndBcastFile(path, buffer);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!buffer.empty(),
                                   "Sample point CSV is empty.");
  std::istringstream input{std::string(buffer.data())};
  std::vector<PointLocation> points;
  ForEachPoint(input, path,
               [&](std::array<amrex::Real, 3> const& requested, std::size_t) {
                 PointLocation point;
                 point.requested = requested;
                 points.push_back(point);
               });
  return points;
}

void LocatePoints(std::vector<PointLocation>& points,
                  std::vector<LBM3D const*> const& levels) {
  for (auto& point : points) {
    for (int level = static_cast<int>(levels.size()) - 1; level >= 0; --level) {
      auto const& solver = *levels[level];
      auto const& geometry = solver.DomainGeometry();
      auto const& domain = geometry.Domain();
      std::array<int, 3> cell{};
      bool inside = true;
      for (int axis = 0; axis < 3; ++axis) {
        amrex::Real const offset =
            (point.requested[axis] - geometry.ProbLo(axis)) /
            geometry.CellSize(axis);
        if (!(offset >= 0.0 && offset < domain.length(axis))) {
          inside = false;
          break;
        }
        cell[axis] = domain.smallEnd(axis) + static_cast<int>(offset);
      }
      if (!inside) {
        continue;
      }
      amrex::IntVect const index(AMREX_D_DECL(cell[0], cell[1], cell[2]));
      auto const intersections =
          solver.DistributionState().boxArray().intersections(
              amrex::Box(index, index));
      if (!intersections.empty()) {
        AMREX_ALWAYS_ASSERT(intersections.size() == 1);
        point.cell = cell;
        point.level = level;
        point.box = intersections.front().first;
        break;
      }
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        point.level >= 0,
        "Sample point lies outside the case domain or valid level cells.");
  }
}

} // namespace

void ValidateSamplePointsInput(std::string const& input_path,
                               amrex::Geometry const& geometry) {
  if (amrex::ParallelDescriptor::IOProcessor()) {
    std::ifstream input(input_path);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(input.is_open(),
                                     "Cannot open lbm3d.sample_points_input: " +
                                         input_path);
    ForEachPoint(input, input_path,
                 [&](std::array<amrex::Real, 3> const& requested,
                     std::size_t line_number) {
                   for (int axis = 0; axis < 3; ++axis) {
                     amrex::Real const offset =
                         (requested[axis] - geometry.ProbLo(axis)) /
                         geometry.CellSize(axis);
                     AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                         offset >= 0.0 &&
                             offset < geometry.Domain().length(axis),
                         "Sample point lies outside the physical domain at "
                         "line " +
                             std::to_string(line_number) + ": " + input_path);
                   }
                 });
  }
  amrex::ParallelDescriptor::Barrier();
}

void WriteSamplePoints(std::vector<LBM3D const*> const& levels,
                       std::string const& input_path,
                       std::string const& output_path) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!levels.empty(),
                                   "Sample points require a solver level.");
  auto points = ReadPoints(input_path);
  LocatePoints(points, levels);

  int const rank = amrex::ParallelDescriptor::MyProc();
  std::vector<DeviceCell> local_cells;
  std::vector<int> local_positions;
  std::vector<std::vector<BoxBatch>> batches(levels.size());
  for (int level = 0; level < levels.size(); ++level) {
    auto const& distribution = levels[level]->DistributionState();
    auto const& mapping = distribution.DistributionMap();
    std::vector<std::vector<int>> by_box(distribution.boxArray().size());
    for (int position = 0; position < points.size(); ++position) {
      auto const& point = points[position];
      if (point.level == level && mapping[point.box] == rank) {
        by_box[point.box].push_back(position);
      }
    }
    batches[level].resize(by_box.size());
    for (int box = 0; box < by_box.size(); ++box) {
      auto& batch = batches[level][box];
      batch.first = static_cast<int>(local_cells.size());
      batch.count = static_cast<int>(by_box[box].size());
      for (int position : by_box[box]) {
        auto const& cell = points[position].cell;
        local_cells.push_back({cell[0], cell[1], cell[2]});
        local_positions.push_back(position);
      }
    }
  }

  amrex::Gpu::DeviceVector<DeviceCell> device_cells(local_cells.size());
  amrex::Gpu::DeviceVector<amrex::Real> device_values(4 * local_cells.size());
  std::vector<amrex::Real> local_values(4 * local_cells.size());
  if (!local_cells.empty()) {
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, local_cells.begin(),
                     local_cells.end(), device_cells.begin());
    amrex::Gpu::streamSynchronizeAll();
    auto const* cells = device_cells.data();
    auto* values = device_values.data();
    for (int level = 0; level < levels.size(); ++level) {
      auto const& solver = *levels[level];
      auto const& distribution = solver.DistributionState();
      auto const physical = solver.MakePhysicalPopulationReader();
      for (amrex::MFIter mfi(distribution, false); mfi.isValid(); ++mfi) {
        BoxBatch const batch = batches[level][mfi.index()];
        if (batch.count == 0) {
          continue;
        }
        auto const field = distribution[mfi].const_array();
        amrex::ParallelFor(
            batch.count, [=] AMREX_GPU_DEVICE(int index) noexcept {
              int const position = batch.first + index;
              auto const& cell = cells[position];
              auto const macro =
                  physical.ReadMoments(field, cell.i, cell.j, cell.k);
              values[4 * position] = macro.rho;
              values[4 * position + 1] = macro.ux;
              values[4 * position + 2] = macro.uy;
              values[4 * position + 3] = macro.uz;
            });
      }
    }
    amrex::Gpu::streamSynchronizeAll();
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, device_values.begin(),
                     device_values.end(), local_values.begin());
    amrex::Gpu::streamSynchronizeAll();
  }

  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const root = amrex::ParallelDescriptor::IOProcessorNumber();
  int const local_count = static_cast<int>(local_positions.size());
  std::vector<int> counts(ranks);
  std::vector<int> offsets(ranks);
  MPI_Comm const communicator = amrex::ParallelDescriptor::Communicator();
  BL_MPI_REQUIRE(MPI_Gather(&local_count, 1, MPI_INT, counts.data(), 1, MPI_INT,
                            root, communicator));
  if (rank == root) {
    for (int sender = 1; sender < ranks; ++sender) {
      offsets[sender] = offsets[sender - 1] + counts[sender - 1];
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        offsets.back() + counts.back() == points.size(),
        "Sample point ownership must cover every requested coordinate once.");
  }
  std::vector<int> gathered_positions(rank == root ? points.size() : 0);
  std::vector<amrex::Real> gathered_values(rank == root ? 4 * points.size()
                                                        : 0);
  BL_MPI_REQUIRE(MPI_Gatherv(local_positions.data(), local_count, MPI_INT,
                             gathered_positions.data(), counts.data(),
                             offsets.data(), MPI_INT, root, communicator));
  std::vector<int> value_counts(ranks);
  std::vector<int> value_offsets(ranks);
  if (rank == root) {
    for (int sender = 0; sender < ranks; ++sender) {
      value_counts[sender] = 4 * counts[sender];
      value_offsets[sender] = 4 * offsets[sender];
    }
  }
  BL_MPI_REQUIRE(MPI_Gatherv(
      local_values.data(), 4 * local_count,
      amrex::ParallelDescriptor::Mpi_typemap<amrex::Real>::type(),
      gathered_values.data(), value_counts.data(), value_offsets.data(),
      amrex::ParallelDescriptor::Mpi_typemap<amrex::Real>::type(), root,
      communicator));
  if (rank != root) {
    return;
  }

  std::vector<amrex::Real> values(4 * points.size());
  std::vector<bool> seen(points.size(), false);
  for (int index = 0; index < gathered_positions.size(); ++index) {
    int const position = gathered_positions[index];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        position >= 0 && position < points.size() && !seen[position],
        "Sample point has a duplicate or missing owner.");
    seen[position] = true;
    for (int component = 0; component < 4; ++component) {
      values[4 * position + component] = gathered_values[4 * index + component];
    }
  }

  std::ofstream output(output_path);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(output.good(),
                                   "Could not write sample point CSV.");
  output << "point,x,y,z,level,i,j,k,cell_x,cell_y,cell_z,rho,ux,uy,uz\n"
         << std::setprecision(17);
  for (int position = 0; position < points.size(); ++position) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(seen[position],
                                     "Sample point has no owner.");
    auto const& point = points[position];
    auto const& geometry = levels[point.level]->DomainGeometry();
    output << position;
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
    for (int component = 0; component < 4; ++component) {
      output << ',' << values[4 * position + component];
    }
    output << '\n';
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(output.good(),
                                   "Could not finish sample point CSV.");
}

} // namespace lbm3d
