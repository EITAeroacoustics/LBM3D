#include "PointGather.H"
#include "OutputMask.H"

#include <DeviceTable.H>
#include <LBM3D.H>
#include <PeerLayout.H>
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_GpuLaunch.H>
#include <algorithm>
#include <tuple>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <array>
#include <algorithm>
#include <tuple>
#include <cmath>
#include <sstream>
#include <iomanip>
#include <limits>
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

std::vector<PointLevel> PointLevels(std::vector<LBM3D const*> const& levels) {
  std::vector<PointLevel> grid;
  for (auto const* solver : levels) {
    auto const& state = solver->DistributionState();
    grid.push_back(
        {solver->DomainGeometry(), state.boxArray(), state.DistributionMap()});
  }
  return grid;
}

PointLookup::PointLookup(std::vector<PointLevel> const& layout)
    : levels(layout) {
  cells.reserve(levels.size());
  for (auto const& level : levels)
    cells.emplace_back(level.boxes);
}

PointLocation PointLookup::Locate(std::array<amrex::Real, 3> const& point,
                                  Bounds bounds) {
  PointLocation result{point};
  for (int l = int(levels.size()) - 1; l >= 0; --l) {
    auto const& g = levels[l].geometry;
    auto const& domain = g.Domain();
    bool inside = true;
    for (int d = 0; d < 3; ++d) {
      // Keep each reader's endpoint convention under roundoff.
      if (bounds == Bounds::Surface &&
          !(point[d] >= g.ProbLo(d) && point[d] < g.ProbHi(d)))
        return result;
      auto const offset = (point[d] - g.ProbLo(d)) / g.CellSize(d);
      if (bounds == Bounds::Probe &&
          !(offset >= 0 && offset < domain.length(d))) {
        inside = false;
        break;
      }
      result.cell[d] = domain.smallEnd(d) + int(std::floor(offset));
    }
    if (!inside)
      continue;
    result.box = cells[l].Find(result.cell);
    if (result.box >= 0) {
      result.level = l;
      break;
    }
  }
  return result;
}

namespace {

void LocatePoints(std::vector<PointLocation>& points,
                  std::vector<PointLevel> const& levels) {
  PointLookup lookup(levels);
  for (auto& point : points) {
    point = lookup.Locate(point.requested, PointLookup::Bounds::Probe);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        point.level >= 0,
        "Sample point lies outside the case domain or valid level cells.");
  }
}

} // namespace

DistributedPoints DistributePoints(std::vector<PointLocation> root_points,
                                   std::vector<PointLevel> const& levels,
                                   OutputMask& mask, std::string const& label,
                                   std::size_t point_offset) {
  static_assert(std::is_trivially_copyable_v<OwnedPoint>);
  constexpr int record_bytes = sizeof(OwnedPoint);
  int const rank = amrex::ParallelDescriptor::MyProc();
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const root = amrex::ParallelDescriptor::IOProcessorNumber();
  DistributedPoints points;
  auto& counts = points.owner_counts;
  std::vector<OwnedPoint> outgoing;
  if (rank == root) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        root_points.size() <= std::numeric_limits<int>::max() / record_bytes,
        "Sample point batch exceeds the MPI byte count range.");
    counts.resize(ranks);
    points.all = std::move(root_points);
    LocatePoints(points.all, levels);
    for (auto const& point : points.all) {
      int const owner = levels[point.level].mapping[point.box];
      ++counts[owner];
    }
    // Keep owner counts in points for the CSV permutation. Only the
    // Scatterv payload uses bytes.
    std::vector<int> next;
    peer_layout::ScaleCounts(counts, next, 1);
    outgoing.resize(points.all.size());
    for (int position = 0; position < points.all.size(); ++position) {
      auto const& point = points.all[position];
      int const owner = levels[point.level].mapping[point.box];
      outgoing[next[owner]++] = {point.cell, point.level, point.box, position};
    }
    // Group by device batch before scattering. Keep the earliest row for
    // solid-cell diagnostics and restore all aliases on the writer only.
    int first = 0, written = 0;
    for (auto& count : counts) {
      int const end = first + count;
      std::sort(outgoing.begin() + first, outgoing.begin() + end,
                [](auto const& a, auto const& b) {
                  return std::tie(a.level, a.box, a.cell, a.position) <
                         std::tie(b.level, b.box, b.cell, b.position);
                });
      int const start = written;
      for (int i = first; i < end; ++i) {
        auto const& current = outgoing[i];
        if (written > start) {
          auto const& prior = outgoing[written - 1];
          if (prior.level == current.level && prior.box == current.box &&
              prior.cell == current.cell) {
            points.aliases.push_back({current.position, prior.position});
            continue;
          }
        }
        if (written != i)
          outgoing[written] = current;
        ++written;
      }
      count = written - start;
      first = end;
    }
    outgoing.resize(written);
    points.csv_rows.reserve(written);
    for (auto const& point : outgoing)
      points.csv_rows.push_back(point.position);
  }
  if (ranks == 1) {
    points.local = std::move(outgoing);
  } else {
    std::vector<int> byte_counts, byte_offsets;
    if (rank == root) {
      byte_counts = counts;
      peer_layout::ScaleCounts(byte_counts, byte_offsets, record_bytes);
    }
    int local_count = 0;
    amrex::ParallelDescriptor::Scatter(&local_count, 1, counts.data(), 1, root);
    points.local.resize(local_count);
    BL_MPI_REQUIRE(MPI_Scatterv(
        outgoing.data(), byte_counts.data(), byte_offsets.data(), MPI_BYTE,
        points.local.data(), local_count * record_bytes, MPI_BYTE, root,
        amrex::ParallelDescriptor::Communicator()));
  }
  if (mask.Enabled()) {
    // Only the owning rank looks up geometry. Reduce a single index once
    // so the root can report the original coordinates without another CSV read.
    int first_solid = std::numeric_limits<int>::max();
    for (auto const& point : points.local) {
      auto const& level = levels[point.level];
      if (mask.Solid(point.level, point.box,
                     level.boxes[point.box].index(amrex::IntVect(point.cell))))
        first_solid = std::min(first_solid, point.position);
    }
    amrex::ParallelDescriptor::ReduceIntMin(first_solid, root);
    if (rank == root && first_solid != std::numeric_limits<int>::max()) {
      auto const& p = points.all[first_solid];
      std::ostringstream message;
      message << std::setprecision(17) << label << " point "
              << point_offset + first_solid << " at (" << p.requested[0] << ", "
              << p.requested[1] << ", " << p.requested[2]
              << ") lies in a fully solid cell on level " << p.level
              << ". Move it into the fluid.";
      amrex::Abort(message.str());
    }
  }
  return points;
}

} // namespace lbm3d::sample_point_detail

namespace lbm3d {
// A single-rank download already has the final row storage. The multi-rank
// root gathers into ordinary CPU memory after downloading its own part.
PointBuffers::PointBuffers()
    : local(Allocator{amrex::The_Pinned_Arena()}),
      received(Allocator{amrex::ParallelDescriptor::NProcs() == 1
                             ? amrex::The_Pinned_Arena()
                             : amrex::The_Cpu_Arena()}) {
  static_assert(4 * sample_point_detail::sample_points_per_batch *
                    sizeof(amrex::Real) <=
                target_bytes);
}

DistributedPoints ReadProbeGroup(std::string const& path,
                                 std::string const& name,
                                 std::vector<PointLevel> const& levels,
                                 OutputMask& mask) {
  using namespace sample_point_detail;
  std::vector<PointLocation> points;
  if (amrex::ParallelDescriptor::IOProcessor()) {
    PointCsvReader reader(path, "probe group " + name);
    PointLocation point;
    while (reader.Next(point)) {
      points.push_back(point);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(points.size() <= sample_points_per_batch,
                                       "Probe group exceeds 65536 points: " +
                                           path);
      auto const& geometry = levels.front().geometry;
      for (int axis = 0; axis < 3; ++axis)
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            point.requested[axis] >= geometry.ProbLo(axis) &&
                point.requested[axis] < geometry.ProbHi(axis),
            "Sample point lies outside the physical domain at line " +
                std::to_string(reader.LineNumber()) + ": " + path);
    }
  }
  return DistributePoints(std::move(points), levels, mask,
                          "Probe group " + name);
}

} // namespace lbm3d

namespace lbm3d::sample_point_detail {
void PointGather::Bind(std::vector<LBM3D const*> const& levels,
                       DistributedPoints& points) {
  m_width = m_extent = 0;
  {
    std::vector<DeviceCell> cells;
    m_batches = BuildPointBatches(levels, std::move(points.local), cells);
    detail::CopyToDevice(cells, m_cells);
  }
  auto const total = points.all.size();
  namespace pd = amrex::ParallelDescriptor;
  m_points = std::move(points.owner_counts);
  auto csv_order = std::move(points.csv_rows);
  if (pd::IOProcessor()) {
    m_counts.resize(m_points.size());
    int const end = peer_layout::ScaleCounts(m_points, m_offsets, 1);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        end == csv_order.size() && end + points.aliases.size() == total,
        "Point owners must cover every requested coordinate.");
  }
  m_rows.assign(total, Row{});
  for (int rank = 0; rank < m_points.size(); ++rank) {
    for (int local = 0; local < m_points[rank]; ++local) {
      int const point = csv_order[m_offsets[rank] + local];
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          point >= 0 && point < total && m_rows[point].owner < 0,
          "Sample point has a duplicate or missing owner.");
      m_rows[point] = {rank, local};
    }
  }
  for (auto [row, source] : points.aliases) {
    AMREX_ALWAYS_ASSERT(m_rows[source].owner >= 0 && m_rows[row].owner < 0);
    m_rows[row] = m_rows[source];
  }
}

void PointGather::Launch(std::vector<LBM3D const*> const& levels,
                         amrex::Gpu::DeviceVector<amrex::Real>& device,
                         int slot, int field_count,
                         amrex::GpuArray<int, 4> fields) const {
  AMREX_ASSERT(levels.size() == m_batches.size());
  for (std::size_t level = 0; level < levels.size(); ++level)
    LaunchPointSampling(*levels[level], m_batches[level], m_cells.data(),
                        device.data(), slot, LocalCount(), field_count, fields);
}

void PointGather::Collect(PointBuffers& buffers,
                          amrex::Gpu::DeviceVector<amrex::Real> const& device,
                          int slots, int fields) {
  namespace pd = amrex::ParallelDescriptor;
  m_fields = fields;
  AMREX_ALWAYS_ASSERT(slots > 0 && peer_layout::Fits(0, slots, fields));
  int const width = slots * fields;
  AMREX_ALWAYS_ASSERT(peer_layout::Fits(0, LocalCount(), width));
  int const local = width * LocalCount();
  AMREX_ALWAYS_ASSERT(local <= device.size());
  bool const serial = pd::NProcs() == 1;
  auto& host = serial ? buffers.received : buffers.local;
  if (local > host.size())
    host.resize(local, amrex::GrowthStrategy::Exact);
  if (local)
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, device.begin(),
                     device.begin() + local, host.begin());
  if (serial)
    return;
  // The last drain can have fewer time slots than earlier ones.
  if (m_width != width) {
    m_counts = m_points;
    m_extent = peer_layout::ScaleCounts(m_counts, m_offsets, width);
    m_width = width;
  }
  if (m_extent > buffers.received.size())
    buffers.received.resize(m_extent, amrex::GrowthStrategy::Exact);
  auto const type = pd::Mpi_typemap<amrex::Real>::type();
  BL_MPI_REQUIRE(MPI_Gatherv(host.data(), local, type, buffers.received.data(),
                             m_counts.data(), m_offsets.data(), type,
                             pd::IOProcessorNumber(), pd::Communicator()));
}

std::span<amrex::Real const> PointGather::Values(PointBuffers const& buffers,
                                                 int point, int slot) const {
  auto const [owner, local] = m_rows[point];
  int const offset =
      m_offsets[owner] + m_fields * (slot * m_points[owner] + local);
  return std::span<amrex::Real const>(buffers.received.data(),
                                      buffers.received.size())
      .subspan(offset, m_fields);
}

std::vector<std::vector<BoxBatch>>
BuildPointBatches(std::vector<LBM3D const*> const& levels,
                  std::vector<OwnedPoint> owned, std::vector<DeviceCell>& cells,
                  std::vector<int>* inverse) {
  if (inverse) {
    inverse->resize(owned.size());
    std::sort(owned.begin(), owned.end(), [](auto const& a, auto const& b) {
      return std::tie(a.level, a.box, a.position) <
             std::tie(b.level, b.box, b.position);
    });
  }
  std::vector<std::vector<BoxBatch>> batches(levels.size());
  cells.reserve(owned.size());
  amrex::Box box;
  int previous_box = -1;
  for (auto const& point : owned) {
    auto& level = batches[point.level];
    if (level.empty() || previous_box != point.box) {
      previous_box = point.box;
      auto const& state = levels[point.level]->DistributionState();
      box = state.boxArray()[point.box];
      int const local = state.localindex(point.box);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          local >= 0, "Sample point owner must hold its grid block.");
      level.push_back(
          {local, static_cast<int>(cells.size()), 0, amrex::BoxIndexer(box)});
    }
    ++level.back().count;
    cells.push_back({box.index(
        amrex::IntVect(point.cell[0], point.cell[1], point.cell[2]))});
    if (inverse) {
      AMREX_ALWAYS_ASSERT(point.position >= 0 &&
                          point.position < inverse->size());
      (*inverse)[point.position] = int(cells.size() - 1);
    }
  }
  return batches;
}

void LaunchPointSampling(LBM3D const& solver,
                         std::vector<BoxBatch> const& batches,
                         DeviceCell const* cells, amrex::Real* values, int slot,
                         int local_point_count, int field_count,
                         amrex::GpuArray<int, 4> fields) {
  if (batches.empty())
    return;
  auto const& distribution = solver.DistributionState();
  auto const physical = solver.MakePhysicalPopulationReader();
  for (auto const& batch : batches) {
    int const local_box = batch.local_box;
    auto const field = distribution.atLocalIdx(local_box).const_array();

    amrex::ParallelFor(batch.count, [=] AMREX_GPU_DEVICE(int index) noexcept {
      int const position = batch.first + index;
      auto const cell = batch.indexer(cells[position].offset);
      auto const macro =
          physical.ReadMoments(field, local_box, cell.x, cell.y, cell.z);
      int const offset = field_count * (slot * local_point_count + position);
      amrex::Real const moments[4]{macro.rho, macro.ux, macro.uy, macro.uz};
      for (int component = 0; component < field_count; ++component) {
        values[offset + component] = moments[fields[component]];
      }
    });
  }
}

} // namespace lbm3d::sample_point_detail
