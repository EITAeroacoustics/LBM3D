#ifndef LBM3D_INTEGRATION_SURFACE_OBSERVER_H_
#define LBM3D_INTEGRATION_SURFACE_OBSERVER_H_

#include "IntegrationBox.H"
#include <SurfaceRows.H>
#include <SurfaceCollectives.H>
#include <PeerExchange.H>
#include <PeerLayout.H>
#include <PeerPayload.H>
#include <cstdio>
#include <cstdlib>
#include "SamplePointPlan.H"
#include "SampleStorage.H"
#include <LBM3D.H>
#include <AMReX_ParallelDescriptor.H>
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

inline amrex::Box PanelSupport(amrex::Geometry const& g, Point const& x) {
  return points::CellSupport(g, x);
}

class IntegrationSurfaceSampler {
  using Grid = std::vector<PointLevel>;
  using Stencil = LinearStencil;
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
  SampleHostBuffer<Values> rows{SampleHostAllocator<Values>()};
  PeerExchange peers;
  std::size_t send_peers = 0, recv_peers = 0;
  int local_offset = 0;
  std::vector<int> send_index;
  std::vector<OwnedPoint> owned;
  std::vector<std::shared_ptr<PointFrame>> frames_out;
  points::PointReadLayout layout;
  amrex::Gpu::DeviceVector<amrex::Real> device;
  std::optional<SampleHostBuffer<double>> incoming;
  SampleHostBuffer<double> outgoing{SampleHostAllocator<double>()};

  std::span<double> Incoming() { return {incoming->data(), incoming->size()}; }

  // Each rank keeps its own row order. Slots are local to a peer and follow
  // first occurrence in request order at both ends of the exchange.
  using CellIndex =
      std::unordered_map<amrex::IntVect, int, amrex::IntVect::hasher>;
  struct Routing {
    // Each cell belongs to one AMReX box and peer in a static level.
    // Link it to its latest face slot so one lookup covers both scopes.
    struct Slot {
      int box, peer_index;
    };
    CellIndex supports;
    std::vector<Slot> slots;
    std::vector<int> requests;
    std::vector<std::vector<int>> reads;
    CellIndex owners;
    bool merge;
    std::vector<int> last_face;
    explicit Routing(bool multi)
        : requests(pd::NProcs()), reads(pd::NProcs()), merge(multi) {}
  };

  static void Interpolate(Stencil const& stencil, std::span<double const> data,
                          double* dst) {
    auto const result = points::Interpolate(
        stencil, 4, [&](int slot) { return data.data() + 4 * slot; });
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
    std::int64_t left = max_surface_panels;
    std::size_t n = 0;
    for (auto const& [layer, face] : faces) {
      if (face.panels <= 0 || face.panels > max_surface_panels)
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
                            std::size_t& pinned_left,
                            std::span<DistributedPoints> probes)
      : level(faces.front().first) {
    std::vector<PlanCounts> counts;
    counts.reserve(faces.size());
    {
      Routing routing(faces.size() > 1);
      segments.reserve(faces.size());
      std::size_t count = 0;
      for (auto const& entry : faces)
        count += SurfaceRows::Local(entry.second.panels).Count();
      terms.reserve(count);
      {
        points::PointLookup lookup(grid);
        for (auto const& entry : faces)
          counts.push_back(
              Plan(entry.second, window, grid, exclude, routing, lookup));
      }
      // No more faces can refer to these indices. Release them before
      // allocating the flattened send list and the peer descriptors.
      CellIndex{}.swap(routing.supports);
      std::vector<int>().swap(routing.last_face);
      // Reuse this batch's owner index before it is released. Only full
      // local coverage avoids another distribution read kernel.
      for (auto& probe : probes) {
        if (probe.frame || probe.local.empty() ||
            probe.local.size() > owned.size())
          continue;
        std::vector<int> slots;
        for (auto const& p : probe.local) {
          if (p.level != level)
            break;
          auto it = routing.owners.find(amrex::IntVect(p.cell));
          if (it == routing.owners.end() || owned[it->second].box != p.box)
            break;
          slots.push_back(it->second);
        }
        if (slots.size() == probe.local.size()) {
          probe.frame = std::make_shared<PointFrame>();
          probe.frame->slots = std::move(slots);
          probe.frame->level = level;
          frames_out.push_back(probe.frame);
        }
      }
      CellIndex{}.swap(routing.owners);
      auto& need = routing.requests;
      std::vector<int> provide(pd::NProcs()), in_offset, out_offset;
      for (int r = 0; r < pd::NProcs(); ++r)
        provide[r] = int(routing.reads[r].size());
      int const self = pd::MyProc();
      need[self] = provide[self] = 0;
      local_offset = peer_layout::ScaleCounts(need, in_offset, 4);
      AMREX_ALWAYS_ASSERT(
          peer_layout::Fits(local_offset / 4, int(owned.size()), 4));
      int const outgoing_values =
          peer_layout::ScaleCounts(provide, out_offset, 4);
      send_index.resize(outgoing_values / 4);
      for (int r = 0; r < pd::NProcs(); ++r) {
        if (need[r])
          peers.receives.push_back({r, in_offset[r], need[r]});
        if (provide[r]) {
          peers.sends.push_back({r, out_offset[r], provide[r]});
          auto& reads = routing.reads[r];
          std::copy(reads.begin(), reads.end(),
                    send_index.begin() + out_offset[r] / 4);
          std::vector<int>().swap(reads);
        }
      }
      auto const& mapping = grid[level].mapping;
      // Local requests refer directly to the download tail, even for split
      // stencils. Only remote reads need a send index or a compaction map.
      for (auto& slot : routing.slots) {
        int const r = mapping[slot.box];
        if (r == self)
          slot.peer_index =
              local_offset / 4 + routing.reads[self][slot.peer_index];
        else
          slot.peer_index += in_offset[r] / 4;
      }
      for (auto& stencil : terms)
        for (auto& slot : stencil.slots)
          slot = routing.slots[slot].peer_index;
    }
    // Compaction moves some stencils to peers but preserves all output rows.
    auto const row_count = terms.size();
    if (pd::NProcs() > 1 && frames > 0)
      Compact(frames);
    send_peers = peers.sends.size();
    recv_peers = peers.receives.size();
    ReserveSurfaceExchange(peers);
    send_index.shrink_to_fit();
    rows.resize(row_count, amrex::GrowthStrategy::Exact);
    // Keep a single receive prefix and download tail. Pin the whole range
    // only when the tail is at least half and the batch fits the shared cap.
    auto const download = 4 * owned.size();
    auto const total = local_offset + download;
    bool const pin =
        frames > 0 && download != 0 &&
        download >= static_cast<std::size_t>(local_offset) &&
        SampleStorage::VectorBytes(total, sizeof(double)) <= pinned_left;
    auto& buffer = incoming.emplace(SampleHostAllocator<double>(pin));
    buffer.resize(total, amrex::GrowthStrategy::Exact);
    if (pin) {
      auto const reserved = CapacityBytes(buffer);
      AMREX_ALWAYS_ASSERT(reserved <= pinned_left);
      pinned_left -= reserved;
    }
    outgoing.resize(4 * send_index.size(), amrex::GrowthStrategy::Exact);
    PlanOverlap();
    Validate(faces, counts, grid[level].geometry, window);
    // Keep the host validation peak in PlannedStorage. With no due step,
    // no owned reads need device offsets or a four-component frame.
    if (frames == 0)
      std::vector<OwnedPoint>().swap(owned);
  }

private:
  PlanCounts Plan(QuadSurface const& box, SamplingWindow window,
                  Grid const& grid, Exclusion const& exclude, Routing& routing,
                  points::PointLookup& lookup) {
    if (!window.Valid() || grid.empty() || !exclude)
      throw std::invalid_argument(box.name + " invalid sampling inputs");
    std::vector<int> requests_per_rank(pd::NProcs()),
        supplies_per_rank(pd::NProcs()), request_offsets, supply_offsets;
    int rank = pd::MyProc(), nr = pd::NProcs();
    auto const [first, end] = SurfaceRows::ForRank(box.panels, rank, nr);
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
    // First requests carry the AMReX grid and low/high words of its valid
    // box offset. Later faces use one negative peer slot. Count MPI words
    // separately from the logical requests used in face diagnostics.
    static_assert(std::numeric_limits<unsigned int>::digits == 32);
    constexpr int cell_words = 3;
    std::vector<int> cells;
    int local = 0;
    constexpr auto bounds = points::PointLookup::Bounds::Surface;
    int const base_slot = int(routing.slots.size());
    std::string error;
    for (int row = first; row < end && error.empty(); ++row) {
      auto panel = box.panel(row);
      if (!(panel.area > 0 && std::isfinite(panel.area))) {
        error = describe(row) + "degenerate panel";
        break;
      }
      Point x = panel.center, moment{};
      auto const center = lookup.Locate(x, bounds);
      if (center.level != level) {
        error = describe(row) + "center outside selected level";
        break;
      }
      auto const support =
          points::CellSupport(g, x, &stencils[row - first].weights);
      double sum = 0;
      for (int k = 0; k < 8; ++k) {
        auto const iv = support.atOffset(k);
        double const w = stencils[row - first].weights[k];
        auto const y = points::CellPosition(g, iv);
        auto [it, inserted] = routing.supports.try_emplace(iv, -1);
        int& slot = it->second;
        if (slot < base_slot) {
          Routing::Slot route;
          if (inserted) {
            int const id = lookup.SupportBox(center, iv, y, support);
            if (id < 0) {
              std::ostringstream s;
              s << describe(row) << "invalid L" << level << " support " << iv;
              error = s.str();
              break;
            }
            route = {id, routing.requests[layer.mapping[id]]++};
            std::uint64_t const offset = layer.boxes[id].index(iv);
            cells.insert(cells.end(), {id, static_cast<int>(offset),
                                       static_cast<int>(offset >> 32)});
          } else {
            route = routing.slots[slot];
            cells.push_back(-1 - route.peer_index);
          }
          slot = int(routing.slots.size());
          routing.slots.push_back(route);
          int const owner = layer.mapping[route.box];
          requests_per_rank[owner] += inserted ? cell_words : 1;
          local += owner == rank;
        }
        stencils[row - first].slots[k] = slot;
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
    if (!routing.merge)
      CellIndex{}.swap(routing.supports);
    int const total = int(routing.slots.size()) - base_slot;
    int const local_words = requests_per_rank[rank];
    requests_per_rank[rank] = 0;
    if (nr > 1) {
      ExchangeSurfaceCounts(requests_per_rank, supplies_per_rank);
      int const ni =
          peer_layout::ScaleCounts(requests_per_rank, request_offsets, 1);
      int const no =
          peer_layout::ScaleCounts(supplies_per_rank, supply_offsets, 1);
      AMREX_ALWAYS_ASSERT(peer_layout::Fits(no, local_words, 1));
      std::vector<int> request(ni), cursor = request_offsets;
      // Retain local records in encounter order and pack only remote ones.
      int kept = 0, pos = 0;
      for (int i = 0; i < total; ++i) {
        int const owner = layer.mapping[routing.slots[base_slot + i].box];
        int const width = cells[pos] < 0 ? 1 : cell_words;
        auto const src = cells.begin() + pos;
        if (owner == rank) {
          if (kept != pos)
            std::copy(src, src + width, cells.begin() + kept);
          kept += width;
        } else {
          std::copy(src, src + width, request.begin() + cursor[owner]);
          cursor[owner] += width;
        }
        pos += width;
      }
      AMREX_ALWAYS_ASSERT(kept == local_words);
      // Reuse the request storage for the local prefix and incoming tail.
      cells.resize(local_words + no);
      auto const received = std::span(cells).subspan(local_words);
      // Receive directly into the rank-ordered tail. Self stays in cells.
      amrex::Vector<pd::Message> transfers;
      ExchangePeerPayloads(received.data(), transfers, [&](auto visit) {
        for (int r = 0; r < nr; ++r)
          if (requests_per_rank[r] || supplies_per_rank[r])
            visit(r,
                  requests_per_rank[r] ? request.data() + request_offsets[r]
                                       : nullptr,
                  requests_per_rank[r], supply_offsets[r],
                  supplies_per_rank[r]);
      });
    }
    int reads = 0;
    int const face_id = int(segments.size());
    // Consume self in its original rank position. This preserves first reads
    // and the first invalid support even when a peer asks for the same cell.
    for (int r = 0; r < nr && error.empty(); ++r) {
      int pos = r == rank ? 0 : local_words + supply_offsets[r];
      int const stop = pos + (r == rank ? local_words : supplies_per_rank[r]);
      auto& indices = routing.reads[r];
      while (pos < stop) {
        int const id = cells[pos++];
        int read;
        if (id < 0) {
          read = indices[-1 - id];
        } else {
          AMREX_ALWAYS_ASSERT(id < layer.boxes.size() &&
                              layer.mapping[id] == rank);
          auto const valid = layer.boxes[id];
          auto const offset =
              (static_cast<std::uint64_t>(cells[pos + 1]) << 32) |
              static_cast<std::uint32_t>(cells[pos]);
          pos += cell_words - 1;
          AMREX_ALWAYS_ASSERT(offset <
                              static_cast<std::uint64_t>(valid.numPts()));
          auto const iv = valid.atOffset(static_cast<amrex::Long>(offset));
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
            if (routing.merge)
              routing.last_face.push_back(0);
          }
          read = entry->second;
          indices.push_back(read);
        }
        // A face can refer to the same owner read from multiple ranks.
        if (routing.merge && routing.last_face[read] != face_id) {
          routing.last_face[read] = face_id;
          ++reads;
        }
      }
    }
    Check(error);
    return {total, total - local, routing.merge ? reads : int(owned.size())};
  }

  void Compact(std::int64_t frames) {
    // All ranks advance the same tag, including those with no routes.
    int const tag = pd::SeqNum();
    if (peers.sends.empty() && peers.receives.empty())
      return;
    // Release the receive-side maps before resizing and building peer sends.
    std::vector<int> offsets;
    auto plan = PrepareReceives(frames, offsets);
    terms.shrink_to_fit();
    PrepareSends(plan, offsets, tag);
  }

  // Assign a whole row to one remote owner only when doing so reduces
  // its payload after retaining all raw slots needed by split rows.
  std::vector<double> PrepareReceives(std::int64_t frames,
                                      std::vector<int>& offsets) {
    // Send-only ranks still consume their peers' plans in PrepareSends.
    if (peers.receives.empty())
      return {};
    int const remote = local_offset / 4;
    std::vector<int> remap(remote, -1);
    std::vector<std::vector<int>> candidates(peers.receives.size());
    {
      // Index by receive interval. Its position stays fixed during compaction.
      std::vector<int> owner(remote);
      for (int p = 0; p < int(peers.receives.size()); ++p) {
        auto const& peer = peers.receives[p];
        std::fill_n(owner.begin() + peer.offset / 4, peer.count / 4, p);
      }
      for (int i = 0; i < int(terms.size()); ++i) {
        auto const& slots = terms[i].slots;
        if (slots.front() < remote &&
            std::all_of(slots.begin(), slots.end(), [&](int slot) {
              return slot < remote && owner[slot] == owner[slots.front()];
            }))
          candidates[owner[slots.front()]].push_back(i);
        else
          for (int slot : slots)
            if (slot < remote)
              remap[slot] = 0;
      }
    }
    // Startup only. One FP64 stream per changed peer: raw count, raw
    // indices, then eight indices and eight weights per row. All indices
    // are bounded by BatchSize and exactly representable in double.
    std::vector<double> plan;
    offsets.reserve(peers.receives.size() + 1);
    int cursor = 0;
    for (std::size_t p = 0; p < peers.receives.size(); ++p) {
      auto& peer = peers.receives[p];
      int const first = peer.offset / 4, count = peer.count / 4;
      auto const& ids = candidates[p];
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
      if (row_index.empty())
        row_index.resize(terms.size());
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
    offsets.push_back(int(plan.size()));
    if (row_index.empty())
      return plan;
    local_offset = 4 * cursor;
    int retained = 0;
    for (int i = 0; i < int(terms.size()); ++i)
      if (row_index[i] >= 0) {
        row_index[i] = retained;
        terms[retained] = terms[i];
        for (auto& slot : terms[retained].slots)
          slot = slot < remote ? remap[slot] : slot - remote + cursor;
        ++retained;
      }
    terms.resize(retained);
    return plan;
  }

  // Only existing peers participate. Post all descriptions first, then
  // consume one peer at a time. A negative count retains the original map.
  void PrepareSends(std::span<double> plan, std::vector<int> const& offsets,
                    int tag) {
    auto comm = pd::Communicator();
    // Same source and tag preserve header/payload order. Keep headers
    // alive through send completion and reuse one payload buffer per rank.
    std::vector<pd::Message> descriptions;
    std::vector<int> lengths;
    int next = 0;
    // plan and lengths must outlive every Asend, even if receiving or
    // decoding another peer's payload runs out of memory. Do not wait for
    // peers that may be blocked on a receive we can no longer satisfy.
    try {
      lengths.resize(peers.receives.size());
      std::size_t messages = lengths.size();
      for (std::size_t i = 0; i < lengths.size(); ++i) {
        lengths[i] = offsets[i + 1] - offsets[i];
        messages += PeerChunks<double>{std::size_t(lengths[i])}.Count();
      }
      descriptions.reserve(messages);
      for (std::size_t i = 0; i < peers.receives.size(); ++i) {
        int const rank = peers.receives[i].rank;
        descriptions.push_back(pd::Asend(&lengths[i], 1, rank, tag, comm));
        PeerChunks<double>{std::size_t(lengths[i])}.ForEach(
            [&](std::size_t first, int count) {
              descriptions.push_back(pd::Asend(plan.data() + offsets[i] + first,
                                               count, rank, tag, comm));
            });
      }
      next = ConsumeDescriptions(tag);
      for (auto& message : descriptions)
        message.wait();
    } catch (...) {
      std::fprintf(stderr, "FW-H plan exchange failed on rank %d\n",
                   pd::MyProc());
      pd::Abort(1, false);
      std::abort();
    }
    source_terms.shrink_to_fit();
    send_index.resize(next);
  }

  int ConsumeDescriptions(int tag) {
    auto comm = pd::Communicator();
    std::vector<double> received;
    int next = 0;
    for (auto& peer : peers.sends) {
      int const first = peer.offset / 4, count = peer.count / 4;
      peer.offset = next * 4;
      int end = 0;
      pd::Recv(&end, 1, peer.rank, tag, comm);
      AMREX_ALWAYS_ASSERT(end > 0);
      received.resize(end);
      PeerChunks<double>{received.size()}.ForEach(
          [&](std::size_t offset, int n) {
            pd::Recv(received.data() + offset, n, peer.rank, tag, comm);
          });
      if (received.front() < 0) {
        if (next != first)
          std::copy(send_index.begin() + first,
                    send_index.begin() + first + count,
                    send_index.begin() + next);
        next += count;
        continue;
      }
      // Resolve every stencil before overwriting this peer's input.
      // Raw slots arrive in increasing order, and a compacted peer
      // always occupies fewer slots than its original interval.
      int const raw = int(received.front());
      int pos = 1 + raw;
      int const first_term = int(source_terms.size());
      while (pos < end) {
        auto& t = source_terms.emplace_back();
        for (auto& slot : t.slots)
          slot = send_index[first + int(received[pos++])];
        for (auto& weight : t.weights)
          weight = received[pos++];
      }
      for (int i = 0; i < raw; ++i)
        send_index[next++] = send_index[first + int(received[1 + i])];
      for (int i = first_term; i < int(source_terms.size()); ++i)
        send_index[next++] = -1 - i;
      AMREX_ALWAYS_ASSERT(next < first + count);
      peer.count = next * 4 - peer.offset;
    }
    return next;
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
      auto data =
          std::span(rows.data(), rows.size()).subspan(face.offset, face.count);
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
          Grid const& grid, Exclusion const& exclude, std::int64_t frames,
          std::span<DistributedPoints> probes = {}) {
    std::vector<std::unique_ptr<IntegrationSurfaceSampler>> result;
    // A history-only restart verifies the surface without binding its device
    // values. Probes still initialize, so they must own their point plan.
    if (frames == 0)
      probes = {};
    std::size_t pinned_left = 8u << 20; // Across all levels on this rank.
    while (!faces.empty()) {
      auto count = BatchSize(faces);
      result.push_back(std::make_unique<IntegrationSurfaceSampler>(
          faces.first(count), window, grid, exclude, frames, pinned_left,
          probes));
      faces = faces.subspan(count);
    }
    return result;
  }

  // The affine preflight has already fixed the host buffers. Each owned
  // point adds precisely one device offset and one four-component reading.
  SampleStorage PlannedStorage() const {
    auto const pin =
        incoming->get_allocator().arena() == amrex::The_Pinned_Arena()
            ? CapacityBytes(*incoming)
            : 0;
    auto const tables = CapacityBytes(
        segments, outgoing, local_runs, rows, terms, source_terms, row_index,
        send_index, peers.receives, peers.sends, peers.messages);
    SampleStorage bytes{
        tables, pin,
        SampleStorage::VectorBytes(owned.size(), sizeof(amrex::Long))};
    if (!pin)
      bytes.Add({CapacityBytes(*incoming)});
    bytes.Add(
        {0, 0,
         SampleStorage::VectorBytes(owned.size(), 4 * sizeof(amrex::Real))});
    return bytes;
  }

  // Bind once after partitioning. Rows and segment names remain at stable
  // addresses until destruction. Sampling overwrites values, never the layout.
  void Initialize(std::vector<LBM3D const*> const& levels,
                  bool report_storage) {
    // The affine preflight, send lists and borrowed probe slots all use
    // this same first-read order, even across split batches.
    layout.Bind(levels, std::move(owned));
    device.resize(4 * std::size_t(layout.LocalCount()),
                  amrex::GrowthStrategy::Exact);
    for (auto& frame : frames_out)
      frame->values = device.data();
    if (report_storage) {
      int local_rows = peers.receives.empty() ? int(rows.size()) : 0;
      for (auto run : local_runs)
        local_rows += run.end - run.begin;
      SampleStorage bytes;
      layout.AddStorage(bytes);
      // Vector capacity only. Pinned storage is a subset of host bytes.
      auto const plan = PlannedStorage();
      auto const host_bytes = SampleStorage::Sum(bytes.host, plan.HostBytes());
      auto const device_bytes =
          SampleStorage::Sum(bytes.device, CapacityBytes(device));
      amrex::AllPrint() << "FWH_BATCH rank=" << pd::MyProc()
                        << " level=" << level << " surfaces=" << segments.size()
                        << " reads=" << layout.LocalCount()
                        << " send_peers=" << send_peers
                        << " recv_peers=" << recv_peers
                        << " pinned_bytes=" << plan.pinned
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
      auto data =
          std::span(rows.data(), rows.size()).subspan(face.offset, face.count);
      bind(RowView{face.name, face.first, data.size(), data.data()});
    }
  }

  // Collective in plan order. Only the bound level is read at coarse time.
  void Sample(LBM3D const& field, double time) {
    if (std::abs(time - field.Time()) > 1.e-12 * std::max(1., std::abs(time)))
      throw std::runtime_error(segments.front().name + " unsynchronized level");
    // The synchronous device-to-host copy fences the same stream as the
    // read kernels. No sampler may return a view of the exchange buffers.
    layout.Launch(level, field, {device.data(), 4, {0, 1, 2, 3}});
    // MPI receives only touch the prefix, never the download range.
    int const tag = peers.Begin(incoming->data());
    DownloadSamples(device, device.size(), *incoming, local_offset);
    Exchange(tag);
    for (auto& frame : frames_out) {
      frame->owner = &field;
      frame->step = field.Step();
    }
  }
};
} // namespace lbm3d::surface
#endif
