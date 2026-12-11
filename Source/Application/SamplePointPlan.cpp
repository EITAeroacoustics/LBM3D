#include "SamplePointPlan.H"

#include <LBM3D.H>
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <array>
#include <cmath>
#include <sstream>
#include <type_traits>
#include <utility>

namespace lbm3d::sample_point_detail {

PointCsvReader::PointCsvReader(std::string const& path,
                               std::string parameter_name)
    : m_input(path), m_path(path) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_input.is_open(), "Cannot open " + parameter_name + ": " + path);
  std::string header;
  std::getline(m_input, header);
  if (!header.empty() && header.back() == '\r') {
    header.pop_back();
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      header == "x,y,z", "Sample point CSV must begin with x,y,z: " + path);
}

bool PointCsvReader::Next(PointLocation& point) {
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

std::vector<PointLocation> ReadPointBatch(PointCsvReader& reader) {
  std::vector<PointLocation> points;
  points.reserve(sample_points_per_batch);
  PointLocation point;
  while (points.size() < sample_points_per_batch && reader.Next(point)) {
    points.push_back(point);
  }
  return points;
}

namespace {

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

void LaunchPointSampling(LBM3D const& solver,
                         std::vector<BoxBatch> const& batches,
                         DeviceCell const* cells, amrex::Real* values, int slot,
                         int local_point_count, int field_count,
                         amrex::GpuArray<int, 4> fields) {
  auto const& distribution = solver.DistributionState();
  auto const physical = solver.MakePhysicalPopulationReader();
  for (amrex::MFIter mfi(distribution, false); mfi.isValid(); ++mfi) {
    int const local_box = distribution.localindex(mfi.index());
    BoxBatch const batch = batches[local_box];
    if (batch.count == 0) {
      continue;
    }
    auto const field = distribution[mfi].const_array();
    amrex::ParallelFor(batch.count, [=] AMREX_GPU_DEVICE(int index) noexcept {
      int const position = batch.first + index;
      auto const& cell = cells[position];
      auto const macro =
          physical.ReadMoments(field, local_box, cell.i, cell.j, cell.k);
      int const offset = field_count * (slot * local_point_count + position);
      amrex::Real const moments[4]{macro.rho, macro.ux, macro.uy, macro.uz};
      for (int component = 0; component < field_count; ++component) {
        values[offset + component] = moments[fields[component]];
      }
    });
  }
}

} // namespace lbm3d::sample_point_detail
