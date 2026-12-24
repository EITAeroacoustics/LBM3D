#ifndef LBM3D_INTEGRATION_SURFACE_OBSERVER_H_
#define LBM3D_INTEGRATION_SURFACE_OBSERVER_H_

#include "IntegrationBox.H"
#include <PeerExchange.H>
#include <PeerLayout.H>
#include "SamplePointPlan.H"
#include <LBM3D.H>
#include <AMReX_ParallelDescriptor.H>
#include <mpi.h>
#include <algorithm>
#include <ArchiveCollectives.H>
#include <array>
#include <string>
#include <vector>
#include <cstdint>
#include <cmath>
#include <utility>
#include <limits>
#include <stdexcept>
#include <memory>
#include <optional>
#include <AMReX_Print.H>
#include <functional>
#include <unordered_map>
#include <sstream>
#include <span>

namespace lbm3d::surface {
namespace points = sample_point_detail;
namespace pd = amrex::ParallelDescriptor;
using Cell = std::array<int, 4>; // global box, i, j, k

// Placement hints and sampling must select the same eight cell centers.
// Retain the division before floor for panels on a grid plane.
inline amrex::Box PanelSupport(amrex::Geometry const& g, Point const& x,
                               Point* fraction = nullptr) {
  amrex::IntVect lo;
  for (int d = 0; d < 3; ++d) {
    double const u = (x[d] - g.ProbLo(d)) / g.CellSize(d) - .5;
    double const lower = std::floor(u);
    lo[d] = g.Domain().smallEnd(d) + int(lower);
    if (fraction)
      (*fraction)[d] = u - lower;
  }
  return amrex::Box(lo, lo + amrex::IntVect(1));
}

class IntegrationSurfaceSampler {
  using Grid = std::vector<PointLevel>;
  // Keep support order fixed without padding every slot to double alignment.
  struct Stencil {
    std::array<int, 8> slots;
    std::array<double, 8> weights;
  };
  struct PlanCounts {
    int supports, remote, reads;
  };
  struct Segment {
    std::string name;
    int first, offset, count;
  };
  int level;
  std::vector<Segment> segments;
  struct Run {
    int begin, end;
  };
  std::vector<Run> local_runs;
  std::vector<Stencil> terms;
  // Negative row indices encode a direct incoming slot as -1-slot.
  // Negative send indices similarly select a source-side stencil.
  std::vector<int> row_index;
  std::vector<Stencil> source_terms;
  std::vector<Values> rows;
  PeerExchange peers;
  int local_offset = 0;
  std::vector<int> send_index;
  std::vector<OwnedPoint> owned;
  std::vector<std::vector<points::BoxBatch>> batches;
  amrex::Gpu::DeviceVector<amrex::Long> cells;
  amrex::Gpu::DeviceVector<amrex::Real> device;
  using HostAllocator = amrex::PolymorphicArenaAllocator<double>;
  std::optional<amrex::PODVector<double, HostAllocator>> incoming;
  std::vector<double> outgoing;

  std::span<double> Incoming() { return {incoming->data(), incoming->size()}; }

  // Each rank keeps its own row order. Slots are local to a peer and follow
  // first occurrence in request order at both ends of the exchange.
  using CellIndex =
      std::unordered_map<amrex::IntVect, int, amrex::IntVect::hasher>;
  struct Routes {
    std::vector<CellIndex> peers;
    std::vector<int> counts;
    explicit Routes(bool merge)
        : peers(merge ? pd::NProcs() : 0), counts(pd::NProcs()) {}
    // Each face already has unique peer requests. Only distinct faces
    // need a second lookup. Slot order never depends on hash iteration.
    int Slot(int rank, amrex::IntVect const& cell) {
      int& next = counts[rank];
      if (!peers.empty()) {
        auto [entry, inserted] = peers[rank].try_emplace(cell, next);
        if (!inserted)
          return entry->second;
      }
      return next++;
    }
  };

  struct Routing {
    // Each cell belongs to one AMReX box and peer in a static level.
    // Link it to its latest face slot so one lookup covers both scopes.
    struct Slot {
      int box, peer_index;
    };
    CellIndex supports;
    std::vector<Slot> slots;
    std::vector<int> requests;
    Routes supplies;
    std::vector<std::vector<int>> reads;
    CellIndex owners;
    explicit Routing(bool merge)
        : requests(pd::NProcs()), supplies(merge), reads(pd::NProcs()) {}
  };

  static void Interpolate(Stencil const& stencil, std::span<double const> data,
                          double* dst) {
    std::array<double, 4> result{};
    for (std::size_t k = 0; k < stencil.slots.size(); ++k)
      for (int c = 0; c < 4; ++c)
        result[c] += stencil.weights[k] * data[4 * stencil.slots[k] + c];
    std::copy(result.begin(), result.end(), dst);
  }

  int RowTerm(int i) const { return row_index.empty() ? i : row_index[i]; }

  void PlanOverlap() {
    // Slots below the download region belong to outstanding receives.
    // Negative ids are already interpolated on a remote rank.
    if (peers.receives.empty())
      return;
    for (int i = 0; i < int(rows.size()); ++i) {
      int id = RowTerm(i);
      if (id < 0)
        continue;
      auto const& slots = terms[id].slots;
      if (std::any_of(slots.begin(), slots.end(),
                      [&](int slot) { return slot < local_offset / 4; }))
        continue;
      if (local_runs.empty() || local_runs.back().end != i)
        local_runs.push_back({i, i + 1});
      else
        ++local_runs.back().end;
    }
  }

  static bool Valid(Values const& v) {
    return v[0] > 0 && std::all_of(v.begin(), v.end(),
                                   [](double x) { return std::isfinite(x); });
  }

  bool Reconstruct(int begin, int end) {
    bool valid = true;
    for (int i = begin; i < end; ++i) {
      auto& v = rows[i];
      int id = RowTerm(i);
      if (id < 0)
        std::copy_n(incoming->data() + 4 * (-1 - id), 4, v.data());
      else
        Interpolate(terms[id], Incoming(), v.data());
      v[4] = (v[0] - 1.) / 3.;
      valid &= Valid(v);
    }
    return valid;
  }

  // Keep the original first failing surface and last failing row on it.
  std::string InvalidRow() const {
    for (auto const& face : segments)
      for (int i = face.count - 1; i >= 0; --i)
        if (!Valid(rows[face.offset + i]))
          return face.name + " invalid field at row " +
                 std::to_string(face.first + i);
    return {};
  }

  static void Check(std::string const& message) {
    int const rank = case_io::FirstFailure(!message.empty());
    if (rank != pd::NProcs())
      throw std::runtime_error(case_io::FailureMessage(rank, message));
  }

public:
  static int SurfaceLevel(Grid const& grid, Point const& x) {
    return points::PointLookup(grid)
        .Locate(x, points::PointLookup::Bounds::Surface)
        .level;
  }

  // Validate irregular cells on the owning rank only. The callback returns
  // an empty string exclusively for a complete, admissible fluid cell.
  using Exclusion = std::function<std::string(int, int, amrex::IntVect const&)>;
  using Surface = std::pair<int, QuadSurface>;
  // Bound the union by eight supports and four scalars per panel, before
  // multiplying counts or narrowing. All ranks split at identical indices.
  static std::size_t BatchSize(std::span<Surface const> faces) {
    std::int64_t left = INT_MAX / 32;
    std::size_t n = 0;
    for (auto const& [layer, face] : faces) {
      if (face.panels <= 0 || face.panels > INT_MAX / 32)
        throw std::invalid_argument(face.name + " invalid panel count");
      if (layer != faces.front().first || face.panels > left)
        break;
      left -= face.panels;
      ++n;
    }
    return n;
  }

  IntegrationSurfaceSampler(std::span<Surface const> faces,
                            SamplingWindow window, Grid const& grid,
                            Exclusion const& exclude, std::int64_t frames,
                            std::size_t& pinned_left)
      : level(faces.front().first) {
    std::vector<PlanCounts> counts;
    counts.reserve(faces.size());
    int incoming_values = 0, outgoing_values = 0;
    {
      Routing routing(faces.size() > 1);
      segments.reserve(faces.size());
      std::size_t count = 0;
      for (auto const& entry : faces)
        count += entry.second.panels * (pd::MyProc() + 1) / pd::NProcs() -
                 entry.second.panels * pd::MyProc() / pd::NProcs();
      terms.reserve(count);
      points::PointLookup lookup(grid);
      for (auto const& entry : faces)
        counts.push_back(
            Plan(entry.second, window, grid, exclude, routing, lookup));
      auto& need = routing.requests;
      auto& provide = routing.supplies.counts;
      std::vector<int> in_offset, out_offset;
      // Reserve the local receive interval but never send it through MPI.
      // Self requests and supplies use the same first-encounter order.
      int const self = pd::MyProc();
      int const local = provide[self];
      need[self] = provide[self] = 0;
      local_offset = peer_layout::ScaleCounts(need, in_offset, 4);
      AMREX_ALWAYS_ASSERT(peer_layout::Fits(local_offset / 4, local, 4));
      in_offset[self] = local_offset;
      incoming_values = local_offset + 4 * local;
      outgoing_values = peer_layout::ScaleCounts(provide, out_offset, 4);
      for (int r = 0; r < pd::NProcs(); ++r) {
        if (need[r])
          peers.receives.push_back({r, in_offset[r], need[r]});
        if (provide[r])
          peers.sends.push_back({r, out_offset[r], provide[r]});
      }
      peers.Reserve();
      auto const& mapping = grid[level].mapping;
      for (auto& slot : routing.slots)
        slot.peer_index += in_offset[mapping[slot.box]] / 4;
      for (auto& stencil : terms)
        for (auto& slot : stencil.slots)
          slot = routing.slots[slot].peer_index;
      send_index.resize(outgoing_values / 4 + local);
      for (int r = 0; r < pd::NProcs(); ++r) {
        int first = (r == self ? outgoing_values : out_offset[r]) / 4;
        auto const& reads = routing.reads[r];
        std::copy(reads.begin(), reads.end(), send_index.begin() + first);
      }
    }
    // Compaction moves some stencils to peers but preserves all output rows.
    auto const row_count = terms.size();
    if (pd::NProcs() > 1 && frames > 0)
      Compact(incoming_values, outgoing_values, frames);
    // The prefix receives remote values. Reuse the device download in
    // the tail for every local reference, including split stencils.
    for (auto& t : terms)
      for (auto& slot : t.slots)
        if (slot >= local_offset / 4)
          slot = local_offset / 4 +
                 send_index[outgoing_values / 4 + slot - local_offset / 4];
    send_index.resize(outgoing_values / 4);
    send_index.shrink_to_fit();
    rows.resize(row_count);
    // Keep a single receive prefix and download tail. Pin the whole range
    // only when the tail is at least half and the batch fits the shared cap.
    auto const download = 4 * owned.size();
    auto const total = local_offset + download;
    bool const pin = frames > 0 && download != 0 &&
                     download >= static_cast<std::size_t>(local_offset) &&
                     total <= pinned_left / sizeof(double);
    auto& buffer = incoming.emplace(HostAllocator{
        pin ? amrex::The_Pinned_Arena() : amrex::The_Cpu_Arena()});
    buffer.resize(total, amrex::GrowthStrategy::Exact);
    if (pin)
      pinned_left -= total * sizeof(double);
    outgoing.resize(outgoing_values);
    PlanOverlap();
    Validate(faces, counts, grid[level].geometry, window);
  }

private:
  PlanCounts Plan(QuadSurface const& box, SamplingWindow window,
                  Grid const& grid, Exclusion const& exclude, Routing& routing,
                  points::PointLookup& lookup) {
    if (window.interval <= 0 || grid.empty() || !exclude)
      throw std::invalid_argument(box.name + " invalid sampling inputs");
    std::vector<int> requests_per_rank(pd::NProcs()),
        supplies_per_rank(pd::NProcs()), request_offsets, supply_offsets;
    int rank = pd::MyProc(), nr = pd::NProcs();
    int first = box.panels * rank / nr;
    int end = box.panels * (rank + 1) / nr;
    segments.push_back({box.name, first, int(terms.size()), end - first});
    auto const& face = segments.back();
    terms.resize(face.offset + face.count);
    auto stencils = std::span(terms).subspan(face.offset);
    auto describe = [&](int row) {
      auto x = box.panel(row).center;
      std::ostringstream s;
      s.precision(17);
      s << box.name << " row " << row << " at (" << x[0] << "," << x[1] << ","
        << x[2] << ") ";
      return s.str();
    };
    if (level < 0 || level >= int(grid.size()))
      throw std::runtime_error(describe(0) + "outside grid");
    auto const& layer = grid[level];
    auto const& g = layer.geometry;
    std::vector<Cell> cells;
    auto locate = [&](Point const& p) {
      return lookup.Locate(p, points::PointLookup::Bounds::Surface);
    };
    int const base_slot = int(routing.slots.size());
    std::string error;
    for (int row = first; row < end && error.empty(); ++row) {
      auto panel = box.panel(row);
      if (!(panel.area > 0 && std::isfinite(panel.area))) {
        error = describe(row) + "degenerate panel";
        break;
      }
      Point x = panel.center, frac{}, moment{};
      if (locate(x).level != level) {
        error = describe(row) + "center outside selected level";
        break;
      }
      auto const support = PanelSupport(g, x, &frac);
      double sum = 0;
      for (int k = 0; k < 8; ++k) {
        auto const iv = support.atOffset(k);
        double w = 1;
        Point y{};
        for (int a = 0; a < 3; ++a) {
          bool const high = iv[a] != support.smallEnd(a);
          w *= high ? frac[a] : 1 - frac[a];
          y[a] = g.CellCenter(iv[a] - g.Domain().smallEnd(a), a);
        }
        auto [it, inserted] = routing.supports.try_emplace(iv, -1);
        int& slot = it->second;
        if (slot < base_slot) {
          Routing::Slot route;
          if (inserted) {
            auto const hit = locate(y);
            // A cell center normally maps back to iv. Still validate the
            // integer support independently when coordinates round differently.
            int const id = amrex::IntVect(hit.cell) == iv
                               ? hit.box
                               : lookup.BoxAt(level, iv);
            if (id < 0 || hit.level != level) {
              std::ostringstream s;
              s << describe(row) << "invalid L" << level << " support " << iv;
              error = s.str();
              break;
            }
            route = {id, routing.requests[layer.mapping[id]]++};
          } else {
            // Reuse the validated box and peer slot, retaining per-face counts.
            route = routing.slots[slot];
          }
          slot = int(routing.slots.size());
          routing.slots.push_back(route);
          cells.push_back({route.box, iv[0], iv[1], iv[2]});
          ++requests_per_rank[layer.mapping[route.box]];
        }
        stencils[row - first].slots[k] = slot;
        stencils[row - first].weights[k] = w;
        sum += w;
        for (int a = 0; a < 3; ++a)
          moment[a] += w * (y[a] - x[a]);
      }
      if (!error.empty())
        break;
      for (int a = 0; a < 3; ++a)
        if (std::abs(sum - 1) > 1.e-12 ||
            std::abs(moment[a]) > 1.e-12 * g.CellSize(a))
          error = describe(row) + "invalid interpolation moments";
    }
    Check(error);
    bool const merge = !routing.supplies.peers.empty();
    if (!merge)
      CellIndex{}.swap(routing.supports);
    int const total = int(cells.size());
    int const local = requests_per_rank[rank];
    requests_per_rank[rank] = 0;
    if (nr > 1) {
      peer_layout::ExchangeCounts(requests_per_rank, supplies_per_rank);
      int const ni =
          peer_layout::ScaleCounts(requests_per_rank, request_offsets, 4);
      int const no =
          peer_layout::ScaleCounts(supplies_per_rank, supply_offsets, 4);
      AMREX_ALWAYS_ASSERT(peer_layout::Fits(no / 4, local, 4));
      std::vector<int> request(ni), cursor = request_offsets;
      // Retain local records in encounter order and pack only remote ones.
      int kept = 0;
      for (int i = 0; i < total; ++i) {
        int const owner = layer.mapping[cells[i][0]];
        if (owner == rank) {
          if (kept != i)
            cells[kept] = cells[i];
          ++kept;
        } else {
          auto& offset = cursor[owner];
          std::copy(cells[i].begin(), cells[i].end(), request.begin() + offset);
          offset += 4;
        }
      }
      AMREX_ALWAYS_ASSERT(kept == local);
      // Reuse the request storage for the local prefix and incoming tail.
      cells.resize(local + no / 4);
      static_assert(sizeof(Cell) == 4 * sizeof(int));
      auto const received = std::span(cells).subspan(local);
      BL_MPI_REQUIRE(MPI_Alltoallv(
          request.data(), requests_per_rank.data(), request_offsets.data(),
          MPI_INT, received.data(), supplies_per_rank.data(),
          supply_offsets.data(), MPI_INT, pd::Communicator()));
    }
    CellIndex unique;
    // Consume self in its original rank position. This preserves first reads
    // and the first invalid support even when a peer asks for the same cell.
    for (int r = 0; r < nr && error.empty(); ++r) {
      auto const records = r == rank ? std::span<Cell const>(cells).first(local)
                                     : std::span<Cell const>(cells).subspan(
                                           local + supply_offsets[r] / 4,
                                           supplies_per_rank[r] / 4);
      for (auto const& [id, i, j, k] : records) {
        amrex::IntVect iv(i, j, k);
        auto [entry, inserted] =
            routing.owners.try_emplace(iv, int(owned.size()));
        if (inserted) {
          auto reason = exclude(level, id, iv);
          if (!reason.empty()) {
            std::ostringstream s;
            s << box.name << " invalid L" << level << " support " << iv << " "
              << reason;
            error = s.str();
            break;
          }
          owned.push_back({{iv[0], iv[1], iv[2]}, level, id, entry->second});
        }
        if (merge)
          unique.try_emplace(iv, 0);
        int slot = routing.supplies.Slot(r, iv);
        if (slot == int(routing.reads[r].size()))
          routing.reads[r].push_back(entry->second);
      }
    }
    Check(error);
    int const reads = int(merge ? unique.size() : owned.size());
    return {total, total - local, reads};
  }

  void Compact(int& in_size, int& out_size, std::int64_t frames) {
    // All ranks advance the same tag, including those with no routes.
    int const tag = pd::SeqNum();
    if (peers.sends.empty() && peers.receives.empty())
      return;
    // Release the receive-side maps before resizing and building peer sends.
    int const local = int(send_index.size()) - out_size / 4;
    std::vector<int> offsets;
    auto plan = PrepareReceives(in_size, local, frames, offsets);
    terms.shrink_to_fit();
    PrepareSends(plan, offsets, tag, local, out_size);
  }

  // Assign a whole row to one remote owner only when doing so reduces
  // its payload after retaining all raw slots needed by split rows.
  std::vector<double> PrepareReceives(int& in_size, int local,
                                      std::int64_t frames,
                                      std::vector<int>& offsets) {
    std::vector<int> remap(in_size / 4, -1);
    std::vector<std::vector<int>> candidates(pd::NProcs());
    row_index.resize(terms.size());
    {
      std::vector<int> owner(in_size / 4, pd::MyProc());
      for (auto peer : peers.receives)
        std::fill_n(owner.begin() + peer.offset / 4, peer.count / 4, peer.rank);
      for (int i = 0; i < int(terms.size()); ++i) {
        auto const& slots = terms[i].slots;
        int rank = owner[slots.front()];
        if (rank != pd::MyProc() &&
            std::all_of(slots.begin(), slots.end(),
                        [&](int slot) { return owner[slot] == rank; }))
          candidates[rank].push_back(i);
        else
          for (int slot : slots)
            remap[slot] = 0;
      }
    }
    // Startup only. One FP64 stream per changed peer: raw count, raw
    // indices, then eight indices and eight weights per row. All indices
    // are bounded by BatchSize and exactly representable in double.
    std::vector<double> plan;
    offsets.reserve(peers.receives.size() + 1);
    int cursor = 0;
    for (auto& peer : peers.receives) {
      int const first = peer.offset / 4, count = peer.count / 4;
      auto const& ids = candidates[peer.rank];
      int const raw =
          std::count(remap.begin() + first, remap.begin() + first + count, 0);
      peer.offset = 4 * cursor;
      // Compare FP64 values saved over the remaining window against
      // the descriptor itself, without counting the affine preflight.
      std::int64_t const saved = count - raw - int(ids.size());
      if (saved <= 0 ||
          4 * saved * frames <= 1 + raw + 16 * std::int64_t(ids.size())) {
        plan.push_back(-1.);
        offsets.push_back(int(plan.size()) - 1);
        for (int i = 0; i < count; ++i)
          remap[first + i] = cursor++;
        continue;
      }
      offsets.push_back(int(plan.size()));
      plan.push_back(raw);
      for (int i = 0; i < count; ++i)
        if (remap[first + i] == 0) {
          plan.push_back(i);
          remap[first + i] = cursor++;
        }
      for (int id : ids) {
        row_index[id] = -1 - cursor++;
        auto const& t = terms[id];
        for (int slot : t.slots)
          plan.push_back(slot - first);
        plan.insert(plan.end(), t.weights.begin(), t.weights.end());
      }

      peer.count = 4 * cursor - peer.offset;
    }
    for (int i = 0; i < local; ++i)
      remap[local_offset / 4 + i] = cursor + i;
    local_offset = 4 * cursor;
    in_size = 4 * (cursor + local);
    int retained = 0;
    for (int i = 0; i < int(terms.size()); ++i)
      if (row_index[i] >= 0) {
        row_index[i] = retained;
        terms[retained] = terms[i];
        for (auto& slot : terms[retained].slots)
          slot = remap[slot];
        ++retained;
      }
    terms.resize(retained);
    if (retained == int(row_index.size()))
      std::vector<int>().swap(row_index);
    offsets.push_back(int(plan.size()));
    return plan;
  }

  // Only existing peers participate. Post all descriptions first, then
  // consume one peer at a time. A negative count retains the original map.
  void PrepareSends(std::span<double> plan, std::vector<int> const& offsets,
                    int tag, int local, int& out_size) {
    auto comm = pd::Communicator();
    for (std::size_t i = 0; i < peers.receives.size(); ++i)
      peers.messages.push_back(pd::Asend(plan.data() + offsets[i],
                                         offsets[i + 1] - offsets[i],
                                         peers.receives[i].rank, tag, comm));
    std::vector<double> received;
    std::vector<int> indices;
    for (auto& peer : peers.sends) {
      auto original = send_index.begin() + peer.offset / 4;
      peer.offset = int(indices.size()) * 4;
      MPI_Status status;
      BL_MPI_REQUIRE(MPI_Probe(peer.rank, tag, comm, &status));
      int end = 0;
      BL_MPI_REQUIRE(MPI_Get_count(&status, MPI_DOUBLE, &end));
      received.resize(end);
      pd::Recv(received.data(), end, peer.rank, tag, comm);
      if (received.front() < 0) {
        indices.insert(indices.end(), original, original + peer.count / 4);
        continue;
      }
      int pos = 0;
      int raw = int(received[pos++]);
      for (int i = 0; i < raw; ++i)
        indices.push_back(original[int(received[pos++])]);
      while (pos < end) {
        indices.push_back(-1 - int(source_terms.size()));
        auto& t = source_terms.emplace_back();
        for (auto& slot : t.slots)
          slot = original[int(received[pos++])];
        for (auto& weight : t.weights)
          weight = received[pos++];
      }
      peer.count = int(indices.size()) * 4 - peer.offset;
    }
    for (auto& message : peers.messages)
      message.wait();
    peers.messages.clear();
    source_terms.shrink_to_fit();
    out_size = int(indices.size()) * 4;
    indices.insert(indices.end(), send_index.end() - local, send_index.end());
    send_index.swap(indices);
  }

  // Remote entries occupy the prefix. Local entries go directly to their
  // disjoint receive interval. Preflight and production share this layout.
  void Exchange(int tag) {
    auto host = Incoming().subspan(local_offset);
    for (std::size_t i = 0; i < outgoing.size(); i += 4) {
      int index = send_index[i / 4];
      if (index < 0)
        Interpolate(source_terms[-1 - index], host, outgoing.data() + i);
      else
        std::copy_n(host.data() + 4 * index, 4, outgoing.data() + i);
    }
    peers.Send(outgoing.data(), tag);
    bool valid = true;
    for (auto run : local_runs)
      valid &= Reconstruct(run.begin, run.end);
    peers.WaitReceives();
    int next = 0;
    for (auto run : local_runs) {
      valid &= Reconstruct(next, run.begin);
      next = run.end;
    }
    valid &= Reconstruct(next, int(rows.size()));
    peers.WaitSends();
    Check(valid ? std::string{} : InvalidRow());
  }

  // Exercise the actual merged routes, including send fan-out, before AA
  // allocation. Per-surface diagnostics retain the original logical counts.
  void Validate(std::span<Surface const> faces,
                std::vector<PlanCounts> const& counts, amrex::Geometry const& g,
                SamplingWindow window) {
    auto host = Incoming().subspan(local_offset);
    for (std::size_t index = 0; index < owned.size(); ++index) {
      auto* dst = host.data() + 4 * index;
      auto const& cell = owned[index].cell;
      dst[0] = 1.;
      for (int a = 0; a < 3; ++a)
        dst[a + 1] = g.CellCenter(cell[a] - g.Domain().smallEnd(a), a);
    }
    Exchange(peers.Begin(incoming->data()));
    for (std::size_t j = 0; j < segments.size(); ++j) {
      auto const& face = segments[j];
      auto const& box = faces[j].second;
      auto data = std::span(rows).subspan(face.offset, face.count);
      double residual = 0;
      for (int i = 0; i < int(data.size()); ++i) {
        auto x = box.panel(face.first + i).center;
        residual = std::max(residual, std::abs(data[i][0] - 1.));
        for (int a = 0; a < 3; ++a)
          residual = std::max(residual,
                              std::abs(data[i][a + 1] - x[a]) / g.CellSize(a));
      }
      Check(residual > 1.e-11
                ? box.name + " routed affine reconstruction failed"
                : "");
      amrex::AllPrint() << "FWH_PLAN " << box.name << " rank=" << pd::MyProc()
                        << " level=" << level << " first=" << face.first
                        << " rows=" << data.size()
                        << " supports=" << counts[j].supports
                        << " remote=" << counts[j].remote
                        << " reads=" << counts[j].reads
                        << " stride=" << window.interval
                        << " affine=" << residual << " panels=" << box.panels
                        << " cell_width=" << g.CellSize(0)
                        << " global_frame_bytes=" << panel_bytes * box.panels
                        << "\n";
    }
  }

public:
  // Group only adjacent same-level surfaces. Preserve configured collective
  // order and each producer's position in the canonical archive.
  static std::vector<std::unique_ptr<IntegrationSurfaceSampler>>
  Prepare(std::span<Surface const> faces, SamplingWindow window,
          Grid const& grid, Exclusion const& exclude, std::int64_t frames) {
    std::vector<std::unique_ptr<IntegrationSurfaceSampler>> result;
    std::size_t pinned_left = 8u << 20; // Across all levels on this rank.
    while (!faces.empty()) {
      auto count = BatchSize(faces);
      result.push_back(std::make_unique<IntegrationSurfaceSampler>(
          faces.first(count), window, grid, exclude, frames, pinned_left));
      faces = faces.subspan(count);
    }
    return result;
  }

  // Bind once after partitioning. Rows and segment names remain at stable
  // addresses until destruction. Sampling overwrites values, never the layout.
  void Initialize(std::vector<LBM3D const*> const& levels,
                  bool report_storage) {
    std::vector<int> inverse;
    batches =
        points::BuildPointBatches(levels, std::move(owned), cells, &inverse);
    for (auto& index : send_index)
      if (index >= 0)
        index = inverse[index];
    for (auto& t : source_terms)
      for (auto& slot : t.slots)
        slot = inverse[slot];
    device.resize(4 * cells.size());
    for (auto& t : terms)
      for (auto& slot : t.slots)
        if (slot >= local_offset / 4)
          slot = local_offset / 4 + inverse[slot - local_offset / 4];
    if (report_storage) {
      int local_rows = peers.receives.empty() ? int(rows.size()) : 0;
      for (auto run : local_runs)
        local_rows += run.end - run.begin;
      std::size_t layout_bytes = segments.capacity() * sizeof(Segment) +
                                 batches.capacity() * sizeof(batches.front());
      for (auto const& b : batches)
        layout_bytes += b.capacity() * sizeof(points::BoxBatch);
      // Vector capacity only. Pinned storage is a subset of host bytes.
      auto const host_bytes =
          layout_bytes +
          (incoming->capacity() + outgoing.capacity()) * sizeof(double) +
          local_runs.capacity() * sizeof(Run) +
          rows.capacity() * sizeof(Values) +
          (terms.capacity() + source_terms.capacity()) * sizeof(terms.front()) +
          row_index.capacity() * sizeof(int) +
          send_index.capacity() * sizeof(int) +
          (peers.receives.capacity() + peers.sends.capacity()) *
              sizeof(PeerExchange::Peer) +
          peers.messages.capacity() * sizeof(pd::Message);
      auto const device_bytes = cells.capacity() * sizeof(amrex::Long) +
                                device.capacity() * sizeof(amrex::Real);
      amrex::AllPrint() << "FWH_BATCH rank=" << pd::MyProc()
                        << " level=" << level << " surfaces=" << segments.size()
                        << " reads=" << cells.size()
                        << " send_peers=" << peers.sends.size()
                        << " recv_peers=" << peers.receives.size()
                        << " pinned_bytes="
                        << (incoming->get_allocator().arena() ==
                                    amrex::The_Pinned_Arena()
                                ? incoming->capacity() * sizeof(double)
                                : 0)
                        << " remote_bytes=" << outgoing.size() * sizeof(double)
                        << " local_rows=" << local_rows
                        << " local_runs=" << local_runs.size()
                        << " host_bytes=" << host_bytes
                        << " device_bytes=" << device_bytes << "\n";
    }
  }
  int Level() const { return level; }
  template <typename Bind> void BindRows(Bind bind) const {
    for (auto const& face : segments) {
      auto data = std::span(rows).subspan(face.offset, face.count);
      bind(RowView{face.name, face.first, data.size(), data.data()});
    }
  }

  // Collective in plan order. Only the bound level is read at coarse time.
  void Sample(LBM3D const& field, double time) {
    if (std::abs(time - field.Time()) > 1.e-12 * std::max(1., std::abs(time)))
      throw std::runtime_error(segments.front().name + " unsynchronized level");
    // The synchronous device-to-host copy fences the same stream as the
    // read kernels. No sampler may return a view of the exchange buffers.
    points::LaunchPointSampling(field, batches[level], cells.data(),
                                device.data(), 0, int(cells.size()), 4,
                                {0, 1, 2, 3});
    // MPI receives only touch the prefix, never the download range.
    int const tag = peers.Begin(incoming->data());
    if (!device.empty())
      amrex::Gpu::copy(amrex::Gpu::deviceToHost, device.begin(), device.end(),
                       incoming->begin() + local_offset);
    Exchange(tag);
  }
};
} // namespace lbm3d::surface
#endif
