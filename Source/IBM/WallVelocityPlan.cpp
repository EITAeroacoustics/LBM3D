#include "CurvedWall.H"
#include "MpiOffsets.H"
#include <GridQuery.H>
#include <MpiProfile.H>
#include <PhysicalPopulations.H>
#include <AMReX_Print.H>
#include <AMReX_BoxIterator.H>
#include <cmath>
#include <map>
#include <limits>

namespace lbm3d::ibm::detail {
namespace {
using Cell = case_io::CellIndex;
namespace pd = amrex::ParallelDescriptor;

// Neighbor discovery is sparse. The same peer order carries the replies.
struct Requests {
  std::vector<Cell> outgoing, incoming;
  std::vector<int> to, from;

  explicit Requests(RankedRecords<Cell> remote, int width = 1) {
    to = GroupByRank(std::move(remote), outgoing, width);
    from = ReceiveOffsets(to, "Wall sample MPI count overflow.", width);
    incoming = ExchangePayload(outgoing, to, from);
  }
};

constexpr int full =
    127; // bit 6 identifies an uncut cell, low six bits are open faces
using Faces = std::map<Cell, int>;

Faces OpenFaces(std::vector<case_io::EbBlock> const& blocks,
                std::vector<SurfelBoxData> const& fluid,
                amrex::BoxArray const& boxes,
                amrex::DistributionMapping const& mapping) {
  Faces special, support;
  for (auto const& box : fluid)
    for (auto const& c : box.fluid_cells)
      special.emplace(c.cell, 0);
  for (auto const& box : blocks)
    for (auto const& p : box.boundaries) {
      auto& mask = special.at(p.cell);
      for (int d = 0; d < 6; ++d)
        if (p.aperture[d] > 0)
          mask |= 1 << d;
      amrex::IntVect const center(p.cell);
      amrex::Box const neighborhood =
          amrex::grow(amrex::Box(center, center), 1);
      for (amrex::BoxIterator it(neighborhood); it.ok(); ++it)
        support.try_emplace(Cell{it()[0], it()[1], it()[2]}, 0);
    }
  auto classify = [&](Cell const& c) {
    auto it = special.find(c);
    return it == special.end() ? full : it->second;
  };
  grid::CellLookup lookup(boxes);
  RankedRecords<Cell> remote;
  for (auto& [cell, mask] : support) {
    int const grid = lookup.Find(cell);
    if (grid < 0)
      continue; // outside L3 cannot be a sample or a connecting cell
    int const owner = mapping[grid];
    if (owner == pd::MyProc())
      mask = classify(cell);
    else
      remote.emplace_back(owner, cell);
  }
  Requests const query(std::move(remote));
  std::vector<int> masks;
  for (auto const& c : query.incoming) {
    int const grid = lookup.Find(c);
    AMREX_ALWAYS_ASSERT(grid >= 0 && mapping[grid] == pd::MyProc());
    masks.push_back(classify(c));
  }
  auto replies = ExchangePayload(masks, query.from, query.to);
  for (std::size_t i = 0; i < replies.size(); ++i)
    support.at(query.outgoing[i]) = replies[i];
  return support;
}

} // namespace
// Walk only shortest face-connected paths inside the eight-corner box.
// EB2 has already rejected disconnected fluid fragments in a single cell.
bool Reachable(Cell const& c, Cell const& target, Faces const& faces) {
  if (c == target)
    return true;
  int const mask = faces.at(c);
  for (int d = 0; d < 3; ++d) {
    if (c[d] == target[d])
      continue;
    int const face = 2 * d + (target[d] > c[d]);
    if (!(mask & (1 << face)))
      continue;
    auto next = c;
    next[d] = target[d];
    if ((faces.at(next) & (1 << (face ^ 1))) && Reachable(next, target, faces))
      return true;
  }
  return false;
}

void CurvedWall::SelectOuter(std::vector<case_io::EbBlock> const& blocks,
                             std::vector<SurfelBoxData> const& fluid,
                             amrex::BoxArray const& boxes,
                             amrex::DistributionMapping const& mapping,
                             double h, EbWallParameters parameters) {
  AMREX_ALWAYS_ASSERT(parameters.Valid());
  auto const height = parameters.height;
  AMREX_ALWAYS_ASSERT(!outer && !field && height > 0 && height <= 2 && h > 0);
  AMREX_ALWAYS_ASSERT(sites.size() <=
                      std::size_t(std::numeric_limits<int>::max()));
  auto const faces = OpenFaces(blocks, fluid, boxes, mapping);
  std::map<Cell, case_io::Point3> centers;
  for (auto const& box : blocks)
    for (auto const& p : box.boundaries)
      centers.emplace(p.cell, p.centroid);
  AMREX_ALWAYS_ASSERT(centers.size() == sites.size());
  std::map<Cell, int> slots;
  double minimum = std::numeric_limits<double>::max(), maximum = 0, sum = 0,
         max_offset = 0;
  RankedRecords<WallReturn::Candidate> proposals;
  grid::CellLookup lookup(boxes);
  for (auto& job : sites) {
    auto const& c = job.cell;
    auto const& center = centers.at(c);
    double best = std::numeric_limits<double>::max();
    Cell selected{};
    amrex::IntVect const iv(c);
    amrex::Box const neighborhood = amrex::grow(amrex::Box(iv, iv), 1);
    for (amrex::BoxIterator it(neighborhood); it.ok(); ++it) {
      Cell const cell{it()[0], it()[1], it()[2]};
      if (faces.at(cell) != full)
        continue;
      double error = 0, distance = 0;
      for (int d = 0; d < 3; ++d) {
        double const delta = cell[d] - c[d] + 0.5 - center[d] / h;
        double const diff = delta + height * job.normal[d];
        error += diff * diff;
        distance -= delta * job.normal[d];
      }
      if (distance <= job.distance || error >= best ||
          !Reachable(c, cell, faces))
        continue;
      selected = cell;
      best = error;
      job.sample_distance = distance;
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        job.sample_distance > 0,
        "No connected outer wall sample at (" + std::to_string(c[0]) + "," +
            std::to_string(c[1]) + "," + std::to_string(c[2]) +
            "). Refine the wall region.");
    job.donor = slots.try_emplace(selected, static_cast<int>(slots.size()))
                    .first->second;
    {
      for (amrex::BoxIterator it(neighborhood); it.ok(); ++it) {
        Cell const cell{it()[0], it()[1], it()[2]};
        bool const extra_cut = cell != c && faces.at(cell) != full;
        if (extra_cut || !Reachable(c, cell, faces))
          continue;
        double cost = 0;
        for (int d = 0; d < 3; ++d) {
          double const delta = cell[d] - c[d] + .5 - center[d] / h;
          cost += delta * delta;
        }
        proposals.emplace_back(
            mapping[lookup.Find(cell)],
            WallReturn::Candidate{cell, c, selected, center, job.normal,
                                  job.sample_distance, cost});
      }
    }
    minimum = std::min(minimum, job.sample_distance);
    maximum = std::max(maximum, job.sample_distance);
    sum += job.sample_distance;
    max_offset = std::max(max_offset, std::sqrt(best));
  }
  response = std::make_unique<WallReturn>(parameters);
  response->Define(std::move(proposals), blocks, boxes, mapping, h, slots,
                   fluid);
  std::vector<Cell> ordered(slots.size());
  for (auto const& [cell, id] : slots)
    ordered[id] = cell;
  outer = std::make_unique<WallVelocityPlan>();
  outer->Define(ordered, boxes, mapping);
  amrex::Long counts[]{amrex::Long(sites.size()), amrex::Long(slots.size()),
                       amrex::Long(outer->RemoteCells())};
  pd::ReduceLongSum(counts, 3);
  pd::ReduceRealMin(minimum);
  pd::ReduceRealMax(maximum);
  pd::ReduceRealMax(max_offset);
  pd::ReduceRealSum(sum);
  AMREX_ALWAYS_ASSERT(counts[0] > 0);
  amrex::Print() << "WALL_SAMPLING target=" << height << " cuts=" << counts[0]
                 << " slots=" << counts[1] << " remote=" << counts[2]
                 << " min_h=" << minimum << " mean_h=" << sum / counts[0]
                 << " max_h=" << maximum << " max_offset_h=" << max_offset
                 << '\n';
}

void WallVelocityPlan::Define(std::vector<Cell> const& requests,
                              amrex::BoxArray const& boxes,
                              amrex::DistributionMapping const& mapping) {
  grid::CellLookup lookup(boxes);
  std::map<Cell, int> slots;
  RankedRecords<Cell> remote;
  auto insert = [&](Cell const& cell, bool requester) {
    int const grid = lookup.Find(cell);
    AMREX_ALWAYS_ASSERT(grid >= 0 &&
                        slots.size() <
                            std::size_t(std::numeric_limits<int>::max() / 3));
    auto [it, added] = slots.try_emplace(cell, int(slots.size()));
    if (added) {
      if (mapping[grid] == pd::MyProc())
        local.push_back({cell, grid, it->second});
      else {
        AMREX_ALWAYS_ASSERT(requester);
        remote.emplace_back(mapping[grid], cell);
      }
    }
    return it->second;
  };
  for (auto const& cell : requests)
    insert(cell, true);
  AMREX_ALWAYS_ASSERT(slots.size() == requests.size());
  Requests query(std::move(remote), 3);
  std::vector<int> send, receive;
  auto append = [](std::vector<int>& list, int slot) {
    for (int d = 0; d < 3; ++d)
      list.push_back(3 * slot + d);
  };
  for (auto const& c : query.incoming)
    append(send, insert(c, false));
  for (auto const& c : query.outgoing)
    append(receive, slots.at(c));
  for (auto& v : query.to)
    v *= 3;
  for (auto& v : query.from)
    v *= 3;
  exchange.Define(query.from, query.to, staging);
  pack.Upload(send);
  unpack.Upload(receive);
  velocity.resize(slots.size() * 3, amrex::GrowthStrategy::Exact);
}

void WallVelocityPlan::Bind(DistributionFab const& field) {
  AMREX_ALWAYS_ASSERT(!state);
  state = &field;
  for (auto& r : local) {
    r.grid = field.localindex(r.grid);
    AMREX_ALWAYS_ASSERT(r.grid >= 0);
  }
  reads.Upload(local);
  std::vector<Read>().swap(local);
}

double const* WallVelocityPlan::Gather(PhysicalPopulationReader const& reader) {
  AMREX_ALWAYS_ASSERT(state);
  if (auto* stats = profile::current) {
    ++stats->wall_velocity_calls;
    stats->wall_velocity_send_bytes += pack.size() * sizeof(double);
    stats->wall_velocity_recv_bytes += unpack.size() * sizeof(double);
  }
  {
    profile::HostTimer const timer(&profile::Metrics::wall_velocity_mpi_s);
    exchange.Begin(staging.receive.data());
  }
  double* result = velocity.data();
  auto const fields = state->const_arrays();
  reads.Submit([=] AMREX_GPU_DEVICE(Read const& job, int) noexcept {
    auto const& c = job.cell;
    auto const m =
        reader.ReadMoments(fields[job.grid], job.grid, c[0], c[1], c[2]);
    result[3 * job.slot] = m.ux;
    result[3 * job.slot + 1] = m.uy;
    result[3 * job.slot + 2] = m.uz;
  });
  ReflectedExchange::Pack(
      pack, staging,
      [=] AMREX_GPU_DEVICE(int slot) noexcept { return result[slot]; });
  {
    profile::HostTimer const timer(&profile::Metrics::wall_velocity_mpi_s);
    exchange.Finish(staging.send.data());
  }
  if (!unpack.empty()) {
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, staging.receive.begin(),
                          staging.receive.begin() + unpack.size(),
                          staging.device.begin());
    auto const* incoming = staging.device.data();
    unpack.Submit([=] AMREX_GPU_DEVICE(int slot, int index) noexcept {
      result[slot] = incoming[index];
    });
  }
  return result;
}

void WallVelocityPlan::AddStorage(ReflectedStorage& bytes) const {
  bytes.Count(bytes.device, reads, pack, unpack, velocity);
  bytes.Staging(staging);
  exchange.AddStorage(bytes);
}

} // namespace lbm3d::ibm::detail
