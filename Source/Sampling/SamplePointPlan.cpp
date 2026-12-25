#include "PointGather.H"
#include "OutputMask.H"

#include <LBM3D.H>
#include <PeerLayout.H>
#include <RefinementBoxLimits.H>
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_TracerParticle_mod_K.H>
#include <AMReX_GpuLaunch.H>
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
#include <unordered_map>
#include <utility>

namespace lbm3d::sample_point_detail {

// Use grid units so division and half-cell rounding agree with the case
// geometry, including coordinates next to an exact cell center.
amrex::Box CellSupport(amrex::Geometry const& g, std::array<double, 3> const& x,
                       std::array<double, 8>* weights) {
  struct Position {
    amrex::GpuArray<double, 3> value;
    AMREX_GPU_HOST_DEVICE double pos(int d) const noexcept { return value[d]; }
  } p;
  amrex::IntVect lo;
  for (int d = 0; d < 3; ++d) {
    p.value[d] = (x[d] - g.ProbLo(d)) / g.CellSize(d);
    lo[d] = int(amrex::Math::floor(p.value[d] - .5));
  }
  if (weights) {
    // Apply the AMReX cell-centered linear interpolator to the eight
    // basis vectors once. Store the resulting operator in the sparse plan.
    static constexpr auto basis = [] {
      std::array<double, 64> a{};
      for (int i = 0; i < 8; ++i)
        a[9 * i] = 1.;
      return a;
    }();
    auto const cube = amrex::Box(lo, lo + amrex::IntVect(1));
    amrex::Array4<double const> const data(basis.data(), amrex::lbound(cube),
                                           amrex::end(cube), 8);
    amrex::IntVect const cell_centered(0);
    amrex::linear_interpolate_to_particle(p, {0., 0., 0.}, {1., 1., 1.}, &data,
                                          weights->data(), &cell_centered, 0, 8,
                                          1);
  }
  lo += g.Domain().smallEnd();
  return amrex::Box(lo, lo + amrex::IntVect(1));
}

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
    : levels(layout), footprints(layout.size()) {
  cells.reserve(levels.size());
  for (auto const& level : levels)
    cells.emplace_back(level.boxes);
}

int PointLookup::FindSupport(int level, amrex::IntVect const& cell,
                             PointLocation const* center,
                             amrex::Box const* stencil) {
  auto& footprint = footprints[level];
  if (!footprint.region.contains(cell)) {
    if (!center || !stencil)
      return cells[level].Find(cell);
    int const source = center->level;
    auto region = *stencil;
    for (int l = source; l < level; ++l) {
      if (!grid::CanRefineByTwo(region))
        return cells[level].Find(cell);
      region.refine(2);
    }
    // Periodic wrapping and roundoff can move a cell outside the
    // projected stencil. Never extrapolate a hit across that boundary.
    if (!region.contains(cell))
      return cells[level].Find(cell);
    if (level == source) {
      grid::Intersections(levels[level].boxes, region, footprint.hits);
    } else {
      // Do not enumerate the descendants of a coarse stencil.
      if (levels[level].boxes.intersects(region))
        return cells[level].Find(cell);
      footprint.hits.clear();
    }
    footprint.region = region;
  }
  for (auto const& [id, part] : footprint.hits)
    if (part.contains(cell))
      return id;
  return -1;
}

PointLocation PointLookup::Locate(std::array<amrex::Real, 3> const& point,
                                  Bounds bounds, PointLocation const* hint,
                                  amrex::Box const* stencil) {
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
    // Probe finer levels first. A panel's valid box proves ownership only
    // for this level and the cell obtained with the original rounding.
    if (hint && hint->level == l &&
        levels[l].boxes[hint->box].contains(amrex::IntVect(result.cell))) {
      result.box = hint->box;
      result.level = l;
      break;
    }
    result.box = FindSupport(l, amrex::IntVect(result.cell), hint, stencil);
    if (result.box >= 0) {
      result.level = l;
      break;
    }
    if (hint && l == hint->level)
      break;
  }
  return result;
}

namespace {

// Keep the first CSV row in each support record until the scatter order
// is known. The unique support vector itself becomes the MPI payload.
std::vector<OwnedPoint> LocatePoints(DistributedPoints& points,
                                     std::vector<PointLocation> root_points,
                                     std::vector<PointLevel> const& levels,
                                     PointMode mode, std::string const& label,
                                     std::size_t point_offset,
                                     bool distribute) {
  bool const linear = mode != PointMode::Cell;
  PointLookup lookup(levels);
  auto const& all = points.all ? *points.all : root_points;
  using Index = std::unordered_map<amrex::IntVect, int, amrex::IntVect::hasher>;
  std::vector<Index> indices(linear ? levels.size() : 0);
  std::vector<OwnedPoint> supports;
  if (mode == PointMode::Linear)
    points.stencils.resize(all.size());
  if (!linear)
    supports.reserve(all.size());
  for (int row = 0; row < all.size(); ++row) {
    if (!points.all) {
      auto& location = root_points[row];
      location = lookup.Locate(location.requested, PointLookup::Bounds::Probe);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          location.level >= 0,
          "Sample point lies outside the case domain or valid level cells.");
    }
    auto const& point = all[row];
    if (!linear) {
      supports.push_back({point.cell, point.level, point.box, row});
      continue;
    }
    auto const& g = levels[point.level].geometry;
    auto const& domain = g.Domain();
    // Preflight only needs this row to determine nonzero support.
    LinearStencil scratch;
    auto& stencil = points.stencils.empty() ? scratch : points.stencils[row];
    auto const box = CellSupport(g, point.requested, &stencil.weights);
    for (int k = 0; k < 8; ++k) {
      auto iv = box.atOffset(k);
      if (stencil.weights[k] == 0.) {
        stencil.slots[k] = -1;
        continue;
      }
      for (int d = 0; d < 3; ++d) {
        if (!g.isPeriodic(d))
          continue;
        if (iv[d] < domain.smallEnd(d))
          iv[d] = domain.bigEnd(d);
        else if (iv[d] > domain.bigEnd(d))
          iv[d] = domain.smallEnd(d);
      }
      auto [it, inserted] =
          indices[point.level].try_emplace(iv, int(supports.size()));
      stencil.slots[k] = it->second;
      if (!inserted)
        continue;
      int const id =
          domain.contains(iv)
              ? lookup.SupportBox(point, iv, CellPosition(g, iv), box)
              : -1;
      if (id < 0) {
        std::ostringstream message;
        message << label << " point " << point_offset + row
                << " requires same-level fluid support for linear "
                   "interpolation, invalid L"
                << point.level << " support " << iv;
        amrex::Abort(message.str());
      }
      if (distribute)
        supports.push_back({{iv[0], iv[1], iv[2]}, point.level, id, row});
    }
  }
  if (distribute && !points.all)
    points.all = std::make_shared<std::vector<PointLocation> const>(
        std::move(root_points));
  return supports;
}

} // namespace

DistributedPoints DistributePoints(std::vector<PointLocation> root_points,
                                   std::vector<PointLevel> const& levels,
                                   OutputMask& mask, std::string const& label,
                                   std::size_t point_offset, PointMode mode,
                                   PointLocations located) {
  bool const linear = mode != PointMode::Cell;
  bool const bind = mode != PointMode::CheckLinear;
  // Geometry is replicated. Only a mask needs owner-side preflight, even
  // on ranks with no cut cells. Sampling itself always binds the owners.
  bool const distribute = bind || mask.Enabled();
  static_assert(std::is_trivially_copyable_v<OwnedPoint>);
  constexpr int record_bytes = sizeof(OwnedPoint);
  int const rank = amrex::ParallelDescriptor::MyProc();
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const root = amrex::ParallelDescriptor::IOProcessorNumber();
  DistributedPoints points;
  points.all = std::move(located);
  auto& counts = points.owner_counts;
  std::vector<OwnedPoint> outgoing;
  if (rank == root) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        (points.all ? points.all->size() : root_points.size()) <=
            std::numeric_limits<int>::max() / record_bytes / (linear ? 8 : 1),
        "Sample point batch exceeds the MPI byte count range.");
    outgoing = LocatePoints(points, std::move(root_points), levels, mode, label,
                            point_offset, distribute);
  }
  if (!distribute)
    return points;
  if (rank == root) {
    counts.resize(ranks);
    auto const owner_of = [&](OwnedPoint const& p) {
      return levels[p.level].mapping[p.box];
    };
    if (bind)
      points.rows.resize(outgoing.size());
    for (int i = 0; i < outgoing.size(); ++i) {
      auto& p = outgoing[i];
      ++counts[owner_of(p)];
      if (linear && bind) {
        // Temporarily use the unbound row to hold the diagnostic index.
        points.rows[i].local = p.position;
        p.position = i;
      }
    }
    // In-place bucket partition. Each swap fills one owner's next slot.
    // The per-owner sort below restores canonical block and CSV order.
    std::vector<int> next;
    peer_layout::ScaleCounts(counts, next, 1);
    int end_slot = 0;
    for (int owner = 0; owner < ranks; ++owner) {
      end_slot += counts[owner];
      while (next[owner] < end_slot) {
        auto& p = outgoing[next[owner]];
        int const target = owner_of(p);
        if (target != owner)
          std::swap(p, outgoing[next[target]]);
        ++next[target];
      }
    }
    // The check-only scatter already carries the first invalid CSV row.
    // It requires no sorted gather layout or inverse permutation.
    if (bind) {
      int first = 0, written = 0;
      for (int owner = 0; owner < ranks; ++owner) {
        auto& count = counts[owner];
        int const end = first + count;
        std::sort(outgoing.begin() + first, outgoing.begin() + end,
                  [](auto const& a, auto const& b) {
                    return std::tie(a.level, a.box, a.cell, a.position) <
                           std::tie(b.level, b.box, b.cell, b.position);
                  });
        int const start = written;
        for (int i = first; i < end; ++i) {
          auto& current = outgoing[i];
          int const position = current.position;
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
              position >= 0 && position < points.rows.size() &&
                  points.rows[position].owner < 0,
              "Sample point has a duplicate or missing owner.");
          if (linear)
            current.position = points.rows[position].local;
          else if (written > start) {
            auto const& prior = outgoing[written - 1];
            if (prior.level == current.level && prior.box == current.box &&
                prior.cell == current.cell) {
              points.rows[position] = points.rows[prior.position];
              continue;
            }
          }
          points.rows[position] = {owner, written - start};
          if (written != i)
            outgoing[written] = current;
          ++written;
        }
        count = written - start;
        first = end;
      }
      outgoing.resize(written);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          first == points.rows.size(),
          "Point owners must cover every requested coordinate.");
    }
  } else if (!points.all) {
    points.all = std::make_shared<std::vector<PointLocation> const>();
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
      auto const offset =
          level.boxes[point.box].index(amrex::IntVect(point.cell));
      auto const* entry = mask.Find(point.level, point.box, offset);
      if (entry && (linear || entry->fraction == 0.))
        first_solid = std::min(first_solid, point.position);
    }
    amrex::ParallelDescriptor::ReduceIntMin(first_solid, root);
    if (rank == root && first_solid != std::numeric_limits<int>::max()) {
      auto const& p = (*points.all)[first_solid];
      std::ostringstream message;
      message << std::setprecision(17) << label << " point "
              << point_offset + first_solid << " at (" << p.requested[0] << ", "
              << p.requested[1] << ", " << p.requested[2]
              << (linear ? ") requires full fluid support for linear "
                           "interpolation on level "
                         : ") lies in a fully solid cell on level ")
              << p.level << ". Move it into the fluid.";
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
                                 OutputMask& mask, bool linear,
                                 PointLocations located) {
  using namespace sample_point_detail;
  std::vector<PointLocation> points;
  if (!located && amrex::ParallelDescriptor::IOProcessor()) {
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
  return DistributePoints(
      std::move(points), levels, mask, "Probe group " + name, 0,
      linear ? PointMode::Linear : PointMode::Cell, std::move(located));
}

} // namespace lbm3d

namespace lbm3d::sample_point_detail {
void PointGather::Bind(std::vector<LBM3D const*> const& levels,
                       DistributedPoints& points) {
  m_batches = BuildPointBatches(levels, std::move(points.local), m_cells);
  // Surface observers initialize before probe plans on this rank.
  if (points.frame) {
    auto& slots = points.frame->slots;
    AMREX_ALWAYS_ASSERT(points.frame->values && slots.size() == m_cells.size());
    m_slots.resize(slots.size());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, slots.begin(), slots.end(),
                     m_slots.begin());
    std::vector<int>().swap(slots);
    m_frame = points.frame;
  }
  m_rows = std::move(points.rows);
  m_stencils = std::move(points.stencils);
  m_points = std::move(points.owner_counts);
  // A single contributing rank always starts at displacement zero, even
  // for a short final drain or when the owner is not the IO processor.
  if (!m_stencils.empty() && !m_rows.empty() &&
      m_points[m_rows.front().owner] == int(m_rows.size())) {
    m_direct_stride = int(m_rows.size());
    for (auto& stencil : m_stencils)
      for (auto& index : stencil.slots)
        if (index >= 0)
          index = m_rows[index].local;
    decltype(m_rows)().swap(m_rows);
  }
}

void PointGather::Collect(Drain& drain, PointBuffers& buffers,
                          amrex::Gpu::DeviceVector<amrex::Real> const& device,
                          int slots, int fields) const {
  namespace pd = amrex::ParallelDescriptor;
  drain.fields = fields;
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
  if (drain.width != width) {
    drain.counts = m_points;
    drain.extent = peer_layout::ScaleCounts(drain.counts, drain.offsets, width);
    drain.width = width;
  }
  if (drain.extent > buffers.received.size())
    buffers.received.resize(drain.extent, amrex::GrowthStrategy::Exact);
  pd::Gatherv(host.data(), local, buffers.received.data(), drain.counts,
              drain.offsets, pd::IOProcessorNumber());
}

std::span<amrex::Real const> PointGather::Values(Drain& drain,
                                                 PointBuffers const& buffers,
                                                 int point, int slot) const {
  auto read = [&](int index) {
    auto const [owner, local] = m_rows[index];
    int const offset = (drain.offsets.empty() ? 0 : drain.offsets[owner]) +
                       drain.fields * (slot * m_points[owner] + local);
    return buffers.received.data() + offset;
  };
  if (m_stencils.empty())
    return {read(point), std::size_t(drain.fields)};
  if (m_direct_stride) {
    auto const* first =
        buffers.received.data() + drain.fields * slot * m_direct_stride;
    drain.interpolated =
        Interpolate(m_stencils[point], drain.fields,
                    [&](int i) { return first + drain.fields * i; });
  } else {
    drain.interpolated = Interpolate(m_stencils[point], drain.fields, read);
  }
  return {drain.interpolated.data(), std::size_t(drain.fields)};
}

// A sparse hierarchy may span a much wider range than its actual storage.
// Split before the virtual box would overflow BoxND::length or ::index.
static bool FitsPointBatch(amrex::BoxND<4> const& box) {
  auto limit = std::numeric_limits<amrex::Long>::max();
  for (int d = 0; d < 4; ++d) {
    auto const n = amrex::Long(box.bigEnd(d)) - box.smallEnd(d) + 1;
    if (n > std::numeric_limits<int>::max() || n > limit)
      return false;
    limit /= n;
  }
  return true;
}

std::vector<std::vector<BoxBatch>>
BuildPointBatches(std::vector<LBM3D const*> const& levels,
                  std::vector<OwnedPoint> owned,
                  amrex::Gpu::DeviceVector<amrex::Long>& cells) {
  std::vector<std::vector<BoxBatch>> batches(levels.size());
  using Allocator = amrex::PolymorphicArenaAllocator<amrex::Long>;
  amrex::PODVector<amrex::Long, Allocator> offsets{
      Allocator{amrex::The_Cpu_Arena()}};
  offsets.resize(owned.size(), amrex::GrowthStrategy::Exact);
  int position = 0;
  while (position < owned.size()) {
    int const first = position, level = owned[first].level;
    auto const& state = levels[level]->DistributionState();
    amrex::BoxND<4> extent;
    int previous_box = -1, local = -1;
    for (; position < owned.size() && owned[position].level == level;
         ++position) {
      auto& point = owned[position];
      if (point.box != previous_box) {
        previous_box = point.box;
        local = state.localindex(point.box);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            local >= 0, "Sample point owner must hold its grid block.");
        auto next = state.boxArray()[point.box].expand<4>();
        next.setRange(3, local);
        if (position != first) {
          next.minBox(extent);
          if (!FitsPointBatch(next))
            break;
        }
        extent = next;
      }
      // Consume the global FAB id in place. Slot order stays unchanged.
      point.box = local;
    }
    batches[level].push_back(
        {first, position - first, amrex::BoxIndexerND<4>(extent)});
    for (int i = first; i < position; ++i) {
      auto const& p = owned[i];
      offsets[i] = extent.index(amrex::IntVect(p.cell).expand<4>(p.box));
    }
  }
  cells.resize(offsets.size());
  if (!offsets.empty())
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, offsets.begin(), offsets.end(),
                     cells.begin());
  return batches;
}

void LaunchPointTargets(LBM3D const& solver,
                        std::vector<BoxBatch> const& batches,
                        amrex::Long const* cells, PointTarget first,
                        PointTarget second) {
  if (batches.empty())
    return;
  auto const fields = solver.DistributionState().const_arrays();
  auto const physical = solver.MakePhysicalPopulationReader();
  for (auto const& batch : batches) {
    amrex::ParallelFor(batch.count, [=] AMREX_GPU_DEVICE(int index) noexcept {
      int const position = batch.first + index;
      auto const cell = batch.indexer.intVect(cells[position]);
      auto const macro = physical.ReadMoments(fields[cell[3]], cell[3], cell[0],
                                              cell[1], cell[2]);
      amrex::Real const moments[4]{macro.rho, macro.ux, macro.uy, macro.uz};
      first.Store(position, moments);
      if (second.values)
        second.Store(position, moments);
    });
  }
}

void LaunchPointSampling(LBM3D const& solver,
                         std::vector<BoxBatch> const& batches,
                         amrex::Long const* cells, amrex::Real* values,
                         int slot, int local_point_count, int field_count,
                         amrex::GpuArray<int, 4> fields) {
  if (batches.empty())
    return;
  LaunchPointTargets(
      solver, batches, cells,
      {values + slot * local_point_count * field_count, field_count, fields},
      {});
}

void PointGather::Launch(std::vector<LBM3D const*> const& levels,
                         PointTarget first, PointTarget second) const {
  AMREX_ASSERT(levels.size() == m_batches.size());
  // The surface may have a different cadence or end before the probes.
  if (auto frame = m_frame.lock(); frame && frame->owner &&
                                   levels[frame->level] == frame->owner &&
                                   frame->step == frame->owner->Step()) {
    auto const* values = frame->values;
    auto const* slots = m_slots.data();
    amrex::ParallelFor(LocalCount(), [=] AMREX_GPU_DEVICE(int i) noexcept {
      auto const* moments = values + 4 * slots[i];
      first.Store(i, moments);
      if (second.values)
        second.Store(i, moments);
    });
    return;
  }
  for (std::size_t level = 0; level < levels.size(); ++level) {
    LaunchPointTargets(*levels[level], m_batches[level], m_cells.data(), first,
                       second);
  }
}

} // namespace lbm3d::sample_point_detail
