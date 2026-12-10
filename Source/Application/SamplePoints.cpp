#include "SamplePoints.H"

#include <LBM3D.H>
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Geometry.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <type_traits>
#include <utility>
#include <vector>

namespace lbm3d {
namespace {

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
  int first = 0;
  int count = 0;
};

constexpr std::size_t sample_points_per_batch = 65536;

class PointCsvReader {
public:
  explicit PointCsvReader(std::string const& path)
      : m_input(path), m_path(path) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_input.is_open(), "Cannot open lbm3d.sample_points_input: " + path);
    std::string header;
    std::getline(m_input, header);
    if (!header.empty() && header.back() == '\r') {
      header.pop_back();
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        header == "x,y,z", "Sample point CSV must begin with x,y,z: " + path);
  }

  bool Next(PointLocation& point) {
    while (std::getline(m_input, m_line)) {
      ++m_line_number;
      if (!m_line.empty() && m_line.back() == '\r') {
        m_line.pop_back();
      }
      if (m_line.empty()) {
        continue;
      }
      char first_comma = 0;
      char second_comma = 0;
      std::istringstream row{m_line};
      bool const parsed = static_cast<bool>(row >> point.requested[0] >>
                                            first_comma >> point.requested[1] >>
                                            second_comma >> point.requested[2]);
      row >> std::ws;
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          parsed && first_comma == ',' && second_comma == ',' && row.eof() &&
              std::isfinite(point.requested[0]) &&
              std::isfinite(point.requested[1]) &&
              std::isfinite(point.requested[2]),
          "Sample point CSV contains an invalid coordinate row at line " +
              std::to_string(m_line_number) + ": " + m_path);
      ++m_point_count;
      return true;
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!m_input.bad(),
                                     "Cannot read sample point CSV: " + m_path);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        m_point_count > 0, "Sample point CSV has no coordinates: " + m_path);
    return false;
  }

  std::size_t LineNumber() const { return m_line_number; }

private:
  std::ifstream m_input;
  std::string m_path;
  std::string m_line;
  std::size_t m_line_number = 1;
  std::size_t m_point_count = 0;
};

std::vector<PointLocation> ReadPointBatch(PointCsvReader& reader) {
  std::vector<PointLocation> points;
  points.reserve(sample_points_per_batch);
  PointLocation point;
  while (points.size() < sample_points_per_batch && reader.Next(point)) {
    points.push_back(point);
  }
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

DistributedPoints DistributePoints(std::vector<PointLocation> root_points,
                                   std::vector<LBM3D const*> const& levels) {
  static_assert(std::is_trivially_copyable_v<OwnedPoint>);
  int const rank = amrex::ParallelDescriptor::MyProc();
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const root = amrex::ParallelDescriptor::IOProcessorNumber();
  MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();
  DistributedPoints points;
  std::vector<int> counts(ranks), offsets(ranks), byte_counts(ranks),
      byte_offsets(ranks);
  std::vector<OwnedPoint> outgoing;
  if (rank == root) {
    points.all = std::move(root_points);
    LocatePoints(points.all, levels);
    for (auto const& point : points.all) {
      int const owner =
          levels[point.level]->DistributionState().DistributionMap()[point.box];
      ++counts[owner];
    }
    for (int owner = 1; owner < ranks; ++owner) {
      offsets[owner] = offsets[owner - 1] + counts[owner - 1];
    }
    auto next = offsets;
    outgoing.resize(points.all.size());
    for (int position = 0; position < points.all.size(); ++position) {
      auto const& point = points.all[position];
      int const owner =
          levels[point.level]->DistributionState().DistributionMap()[point.box];
      outgoing[next[owner]++] = {point.cell, point.level, point.box, position};
    }
    for (int owner = 0; owner < ranks; ++owner) {
      byte_counts[owner] = counts[owner] * sizeof(OwnedPoint);
      byte_offsets[owner] = offsets[owner] * sizeof(OwnedPoint);
    }
  }
  int local_count = 0;
  BL_MPI_REQUIRE(MPI_Scatter(counts.data(), 1, MPI_INT, &local_count, 1,
                             MPI_INT, root, comm));
  points.local.resize(local_count);
  BL_MPI_REQUIRE(
      MPI_Scatterv(outgoing.data(), byte_counts.data(), byte_offsets.data(),
                   MPI_BYTE, points.local.data(),
                   local_count * sizeof(OwnedPoint), MPI_BYTE, root, comm));
  return points;
}

} // namespace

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
                           std::vector<PointLocation> root_points,
                           std::ofstream& output, std::size_t point_offset) {
  auto distributed = DistributePoints(std::move(root_points), levels);
  auto const& points = distributed.all;
  auto const& owned_points = distributed.local;

  int const rank = amrex::ParallelDescriptor::MyProc();
  std::vector<DeviceCell> local_cells;
  std::vector<int> local_positions;
  std::vector<std::vector<BoxBatch>> batches(levels.size());
  for (int level = 0; level < levels.size(); ++level) {
    auto const& distribution = levels[level]->DistributionState();
    std::vector<std::vector<int>> by_box(distribution.local_size());
    for (int index = 0; index < owned_points.size(); ++index) {
      if (owned_points[index].level == level) {
        int const local_box = distribution.localindex(owned_points[index].box);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            local_box >= 0, "Sample point owner must hold its grid block.");
        by_box[local_box].push_back(index);
      }
    }
    batches[level].resize(by_box.size());
    for (int box = 0; box < by_box.size(); ++box) {
      auto& batch = batches[level][box];
      batch.first = static_cast<int>(local_cells.size());
      batch.count = static_cast<int>(by_box[box].size());
      for (int index : by_box[box]) {
        auto const& point = owned_points[index];
        auto const& cell = point.cell;
        local_cells.push_back({cell[0], cell[1], cell[2]});
        local_positions.push_back(point.position);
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
        int const local_box = distribution.localindex(mfi.index());
        BoxBatch const batch = batches[level][local_box];
        if (batch.count == 0) {
          continue;
        }
        auto const field = distribution[mfi].const_array();
        amrex::ParallelFor(
            batch.count, [=] AMREX_GPU_DEVICE(int index) noexcept {
              int const position = batch.first + index;
              auto const& cell = cells[position];
              auto const macro = physical.ReadMoments(field, local_box, cell.i,
                                                      cell.j, cell.k);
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

  std::vector<int> gathered_index(points.size(), -1);
  for (int index = 0; index < gathered_positions.size(); ++index) {
    int const position = gathered_positions[index];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        position >= 0 && position < points.size() &&
            gathered_index[position] < 0,
        "Sample point has a duplicate or missing owner.");
    gathered_index[position] = index;
  }

  for (int position = 0; position < points.size(); ++position) {
    int const index = gathered_index[position];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(index >= 0, "Sample point has no owner.");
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
    for (int component = 0; component < 4; ++component) {
      output << ',' << gathered_values[4 * index + component];
    }
    output << '\n';
  }
}

} // namespace

void WriteSamplePoints(std::vector<LBM3D const*> const& levels,
                       std::string const& input_path,
                       std::string const& output_path) {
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
    WriteSamplePointBatch(levels, std::move(requested), output, point_offset);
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
