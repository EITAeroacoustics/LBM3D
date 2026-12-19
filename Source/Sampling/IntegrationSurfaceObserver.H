#ifndef LBM3D_INTEGRATION_SURFACE_OBSERVER_H_
#define LBM3D_INTEGRATION_SURFACE_OBSERVER_H_

#include "IntegrationBox.H"
#include "SamplePointPlan.H"
#include "StepObserver.H"
#include <LBM3D.H>
#include <AMReX_ParallelDescriptor.H>
#include <mpi.h>
#include <algorithm>
#include <memory>
#include <AMReX_Print.H>
#include <functional>
#include <map>
#include <sstream>
#include <span>

namespace lbm3d::surface {
namespace points = sample_point_detail;
namespace pd = amrex::ParallelDescriptor;
using Cell = std::array<int, 4>; // global box, i, j, k

class IntegrationSurfaceSampler {
  using Levels = StepObserver::Levels;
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
  std::vector<Stencil> terms;
  std::vector<Values> rows;
  struct Peer {
    int rank, offset, count;
  };
  std::vector<Peer> receives, sends;
  std::vector<pd::Message> messages;
  int local_offset = 0;
  std::vector<int> send_index;
  std::vector<OwnedPoint> owned;
  std::vector<std::vector<points::BoxBatch>> batches;
  amrex::Gpu::DeviceVector<points::DeviceCell> cells;
  amrex::Gpu::DeviceVector<amrex::Real> device;
  std::vector<amrex::Real> host;
  std::vector<double> incoming, outgoing;

  // Each rank keeps its own row order. Slots are local to a peer and follow
  // first occurrence in request order at both ends of the exchange.
  struct Routes {
    std::vector<std::map<Cell, int>> peers;
    explicit Routes(int ranks) : peers(ranks) {}

    // Record the slot in the destination peer only on the requesting side.
    void Merge(std::vector<int> const& data, std::vector<int> const& counts,
               std::vector<int> const& offsets,
               std::vector<std::pair<int, int>>* slots) {
      for (int r = 0; r < int(peers.size()); ++r) {
        auto& peer = peers[r];
        for (int i = offsets[r]; i < offsets[r] + counts[r]; i += 4) {
          Cell key{data[i], data[i + 1], data[i + 2], data[i + 3]};
          int slot = peer.try_emplace(key, int(peer.size())).first->second;
          if (slots)
            slots->emplace_back(r, slot);
        }
      }
    }
  };

  static std::string Reconstruct(Segment const& face, std::span<Values> rows,
                                 std::span<Stencil const> terms,
                                 std::span<double const> incoming) {
    std::string error;
    for (int i = 0; i < int(rows.size()); ++i) {
      auto& v = rows[i];
      v = {};
      auto const& stencil = terms[i];
      for (std::size_t k = 0; k < stencil.slots.size(); ++k)
        for (int c = 0; c < 4; ++c)
          v[c] += stencil.weights[k] * incoming[4 * stencil.slots[k] + c];
      v[4] = (v[0] - 1.) / 3.;
      if (!(v[0] > 0) || !std::all_of(v.begin(), v.end(), [](double x) {
            return std::isfinite(x);
          }))
        error = face.name + " invalid field at row " +
                std::to_string(face.first + i);
    }
    return error;
  }

  static void Check(std::string message) {
    int rank = message.empty() ? INT_MAX : pd::MyProc();
    pd::ReduceIntMin(rank);
    if (rank == INT_MAX)
      return;
    int length = message.size();
    pd::Bcast(&length, 1, rank);
    message.resize(length);
    pd::Bcast(message.data(), length, rank);
    throw std::runtime_error(message);
  }

  static int Locate(Grid const& grid, Point const& x) {
    for (int l = int(grid.size()) - 1; l >= 0; --l) {
      auto const& g = grid[l].geometry;
      amrex::IntVect iv;
      for (int a = 0; a < 3; ++a) {
        if (!(x[a] >= g.ProbLo(a) && x[a] < g.ProbHi(a)))
          return -1;
        iv[a] = g.Domain().smallEnd(a) +
                int(std::floor((x[a] - g.ProbLo(a)) / g.CellSize(a)));
      }
      if (grid[l].boxes.contains(iv))
        return l;
    }
    return -1;
  }

  static int Offsets(std::vector<int>& counts, std::vector<int>& offsets) {
    int n = 0;
    for (int x : counts) {
      offsets.push_back(n);
      n += 4 * x;
    }
    for (auto& x : counts)
      x *= 4;
    return n;
  }

public:
  static int SurfaceLevel(Grid const& grid, Point const& x) {
    return Locate(grid, x);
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
                            Exclusion const& exclude)
      : level(faces.front().first) {
    std::vector<PlanCounts> counts;
    counts.reserve(faces.size());
    int incoming_values = 0, outgoing_values = 0;
    {
      Routes requests(pd::NProcs()), supplies(pd::NProcs());
      std::vector<std::pair<int, int>> slots;
      segments.reserve(faces.size());
      std::size_t count = 0;
      for (auto const& entry : faces)
        count += entry.second.panels * (pd::MyProc() + 1) / pd::NProcs() -
                 entry.second.panels * pd::MyProc() / pd::NProcs();
      terms.reserve(count);
      for (auto const& entry : faces)
        counts.push_back(Plan(entry.second, window, grid, exclude, requests,
                              supplies, slots));
      // Rebase the compact peer slots once. No per-frame searches or sorting.
      std::vector<int> need(pd::NProcs()), provide(pd::NProcs());
      std::vector<int> in_offset, out_offset;
      for (int r = 0; r < pd::NProcs(); ++r) {
        need[r] = int(requests.peers[r].size());
        provide[r] = int(supplies.peers[r].size());
      }
      // Reserve the local receive interval but never send it through MPI.
      // Self requests and supplies use the same first-encounter order.
      int const self = pd::MyProc();
      int const local = provide[self];
      incoming_values = Offsets(need, in_offset);
      need[self] = provide[self] = 0;
      outgoing_values = Offsets(provide, out_offset);
      local_offset = in_offset[self];
      for (int r = 0; r < pd::NProcs(); ++r) {
        if (need[r])
          receives.push_back({r, in_offset[r], need[r]});
        if (provide[r])
          sends.push_back({r, out_offset[r], provide[r]});
      }
      messages.reserve(receives.size() + sends.size());
      for (auto& stencil : terms)
        for (auto& slot : stencil.slots) {
          auto [peer, index] = slots[slot];
          slot = index + in_offset[peer] / 4;
        }
      requests.peers.clear();
      std::map<Cell, int> reads;
      send_index.resize(outgoing_values / 4 + local);
      for (int r = 0; r < pd::NProcs(); ++r) {
        auto& peer = supplies.peers[r];
        int const first = (r == self ? outgoing_values : out_offset[r]) / 4;
        // Transfer nodes in the original cell order without duplicating the
        // routing tree. Duplicate keys share the first device read.
        while (!peer.empty()) {
          auto node = peer.extract(peer.begin());
          int const index = node.mapped();
          node.mapped() = int(reads.size());
          auto result = reads.insert(std::move(node));
          auto const& [cell, read] = *result.position;
          if (result.inserted)
            owned.push_back(
                {{cell[1], cell[2], cell[3]}, level, cell[0], read});
          send_index[first + index] = read;
        }
      }
    }
    // Allocate steady-state payloads only after the temporary routes expire.
    rows.resize(terms.size());
    incoming.resize(incoming_values);
    outgoing.resize(outgoing_values);
    Validate(faces, counts, grid[level].geometry, window);
  }

private:
  PlanCounts Plan(QuadSurface const& box, SamplingWindow window,
                  Grid const& grid, Exclusion const& exclude, Routes& requests,
                  Routes& supplies,
                  std::vector<std::pair<int, int>>& route_slots) {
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
    std::map<Cell, int> unique;
    std::string error;
    for (int row = first; row < end && error.empty(); ++row) {
      auto panel = box.panel(row);
      if (!(panel.area > 0 && std::isfinite(panel.area))) {
        error = describe(row) + "degenerate panel";
        break;
      }
      Point x = panel.center, frac{}, moment{};
      if (Locate(grid, x) != level) {
        error = describe(row) + "center outside selected level";
        break;
      }
      amrex::IntVect base;
      for (int a = 0; a < 3; ++a) {
        double u = (x[a] - g.ProbLo(a)) / g.CellSize(a) - .5;
        base[a] = g.Domain().smallEnd(a) + int(std::floor(u));
        frac[a] = u - std::floor(u);
      }
      double sum = 0;
      for (int k = 0; k < 8; ++k) {
        auto iv = base;
        double w = 1;
        Point y{};
        for (int a = 0; a < 3; ++a) {
          bool high = k & (1 << a);
          iv[a] += high;
          w *= high ? frac[a] : 1 - frac[a];
          y[a] = g.ProbLo(a) +
                 (iv[a] - g.Domain().smallEnd(a) + .5) * g.CellSize(a);
        }
        auto hits = layer.boxes.intersections(amrex::Box(iv, iv));
        if (hits.size() != 1 || Locate(grid, y) != level) {
          std::ostringstream s;
          s << describe(row) << "invalid L" << level << " support " << iv;
          error = s.str();
          break;
        }
        int id = hits.front().first;
        Cell key{id, iv[0], iv[1], iv[2]};
        auto it = unique.try_emplace(key, int(unique.size())).first;
        stencils[row - first].slots[k] = it->second;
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
    for (auto const& entry : unique)
      ++requests_per_rank[layer.mapping[entry.first[0]]];
    auto comm = pd::Communicator();
    BL_MPI_REQUIRE(MPI_Alltoall(requests_per_rank.data(), 1, MPI_INT,
                                supplies_per_rank.data(), 1, MPI_INT, comm));
    int ni = Offsets(requests_per_rank, request_offsets),
        no = Offsets(supplies_per_rank, supply_offsets);
    std::vector<int> request(ni), supply(no), cursor = request_offsets,
                                              slots(unique.size());
    for (auto const& [key, index] : unique) {
      auto& offset = cursor[layer.mapping[key[0]]];
      slots[index] = offset / 4;
      std::copy(key.begin(), key.end(), request.begin() + offset);
      offset += 4;
    }
    int const base = int(route_slots.size());
    for (auto& stencil : stencils)
      for (auto& slot : stencil.slots)
        slot = base + slots[slot];
    BL_MPI_REQUIRE(MPI_Alltoallv(request.data(), requests_per_rank.data(),
                                 request_offsets.data(), MPI_INT, supply.data(),
                                 supplies_per_rank.data(),
                                 supply_offsets.data(), MPI_INT, comm));
    // Different output ranks can request the same cell. Read it once on
    // its owner, then fan out in the original MPI request order.
    unique.clear();
    for (int i = 0; i < no; i += 4) {
      int id = supply[i];
      amrex::IntVect iv(supply[i + 1], supply[i + 2], supply[i + 3]);
      Cell key{id, iv[0], iv[1], iv[2]};
      auto [entry, inserted] = unique.try_emplace(key, int(unique.size()));
      if (!inserted)
        continue;
      auto reason = exclude(level, id, iv);
      if (!reason.empty()) {
        std::ostringstream s;
        s << box.name << " invalid L" << level << " support " << iv << " "
          << reason;
        error = s.str();
        break;
      }
    }
    Check(error);
    int const reads = int(unique.size());
    unique.clear();
    requests.Merge(request, requests_per_rank, request_offsets, &route_slots);
    supplies.Merge(supply, supplies_per_rank, supply_offsets, nullptr);
    return {ni / 4, (ni - requests_per_rank[rank]) / 4, reads};
  }

  // Remote entries occupy the prefix. Local entries go directly to their
  // disjoint receive interval. Preflight and production share this layout.
  template <class Fill> void Exchange(Fill fill) {
    // Even ranks with no peers advance the same tag sequence.
    int const tag = pd::SeqNum();
    auto const comm = pd::Communicator();
    messages.clear();
    for (auto p : receives)
      messages.push_back(
          pd::Arecv(incoming.data() + p.offset, p.count, p.rank, tag, comm));
    std::size_t next = 0;
    for (std::size_t i = 0; i < outgoing.size(); i += 4)
      fill(send_index[next++], outgoing.data() + i);
    for (auto p : sends)
      messages.push_back(
          pd::Asend(outgoing.data() + p.offset, p.count, p.rank, tag, comm));
    for (std::size_t i = local_offset; next < send_index.size(); i += 4)
      fill(send_index[next++], incoming.data() + i);
    for (auto& message : messages)
      message.wait();
    ReconstructRows();
  }

  // Exercise the actual merged routes, including send fan-out, before AA
  // allocation. Per-surface diagnostics retain the original logical counts.
  void Validate(std::span<Surface const> faces,
                std::vector<PlanCounts> const& counts, amrex::Geometry const& g,
                SamplingWindow window) {
    Exchange([&](int index, double* dst) {
      auto const& cell = owned[index].cell;
      dst[0] = 1.;
      for (int a = 0; a < 3; ++a)
        dst[a + 1] = g.ProbLo(a) +
                     (cell[a] - g.Domain().smallEnd(a) + .5) * g.CellSize(a);
    });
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

  void ReconstructRows() {
    std::string error;
    for (std::size_t i = 0; i < segments.size(); ++i) {
      auto const& face = segments[i];
      auto data = std::span(rows).subspan(face.offset, face.count);
      error = Reconstruct(face, data,
                          std::span(terms).subspan(face.offset, face.count),
                          incoming);
      if (!error.empty())
        break;
    }
    Check(error);
  }

public:
  // Group only adjacent same-level surfaces. Preserve configured collective
  // order and each producer's position in the canonical archive.
  static std::vector<std::unique_ptr<IntegrationSurfaceSampler>>
  Prepare(std::span<Surface const> faces, SamplingWindow window,
          Grid const& grid, Exclusion const& exclude) {
    std::vector<std::unique_ptr<IntegrationSurfaceSampler>> result;
    while (!faces.empty()) {
      auto count = BatchSize(faces);
      result.push_back(std::make_unique<IntegrationSurfaceSampler>(
          faces.first(count), window, grid, exclude));
      faces = faces.subspan(count);
    }
    return result;
  }

  void Initialize(Levels const& levels, bool report_storage) {
    std::vector<int> positions;
    std::vector<points::DeviceCell> local;
    batches =
        points::BuildPointBatches(levels, std::move(owned), local, positions);
    cells.resize(local.size());
    // Convert the fan-out map from request order to device batch order.
    std::vector<int> inverse(positions.size());
    for (int i = 0; i < int(positions.size()); ++i)
      inverse[positions[i]] = i;
    for (auto& index : send_index)
      index = inverse[index];
    device.resize(4 * local.size());
    host.resize(device.size());
    if (!local.empty())
      amrex::Gpu::copy(amrex::Gpu::hostToDevice, local.begin(), local.end(),
                       cells.begin());
    if (report_storage) {
      auto const host_bytes =
          host.capacity() * sizeof(amrex::Real) +
          (incoming.capacity() + outgoing.capacity()) * sizeof(double) +
          rows.capacity() * sizeof(Values) +
          terms.capacity() * sizeof(terms.front()) +
          send_index.capacity() * sizeof(int) +
          (receives.capacity() + sends.capacity()) * sizeof(Peer) +
          messages.capacity() * sizeof(pd::Message);
      auto const device_bytes = cells.capacity() * sizeof(points::DeviceCell) +
                                device.capacity() * sizeof(amrex::Real);
      amrex::AllPrint() << "FWH_BATCH rank=" << pd::MyProc()
                        << " level=" << level << " surfaces=" << segments.size()
                        << " reads=" << cells.size()
                        << " send_peers=" << sends.size()
                        << " recv_peers=" << receives.size()
                        << " remote_bytes=" << outgoing.size() * sizeof(double)
                        << " host_bytes=" << host_bytes
                        << " device_bytes=" << device_bytes << "\n";
    }
  }
  std::size_t Sample(Levels const& levels, std::span<std::size_t const> slots,
                     std::vector<RowView>& views) {
    double time = levels.front()->Time();
    if (std::abs(time - levels[level]->Time()) >
        1.e-12 * std::max(1., std::abs(time)))
      throw std::runtime_error(segments.front().name + " unsynchronized level");
    // The synchronous device-to-host copy fences the same stream as the
    // read kernels. No sampler may return a view of the exchange buffers.
    points::LaunchPointSampling(*levels[level], batches[level], cells.data(),
                                device.data(), 0, int(cells.size()), 4,
                                {0, 1, 2, 3});
    if (!host.empty())
      amrex::Gpu::copy(amrex::Gpu::deviceToHost, device.begin(), device.end(),
                       host.begin());
    Exchange([&](int index, double* dst) {
      std::copy_n(host.data() + 4 * index, 4, dst);
    });
    for (std::size_t i = 0; i < segments.size(); ++i) {
      auto const& face = segments[i];
      auto data = std::span(rows).subspan(face.offset, face.count);
      views[slots[i]] = {face.name, face.first, data.size(), data.data()};
    }
    return segments.size();
  }
};
} // namespace lbm3d::surface
#endif
