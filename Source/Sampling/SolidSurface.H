#ifndef LBM3D_SOLID_SURFACE_H_
#define LBM3D_SOLID_SURFACE_H_
#include "SurfaceData.H"
#include <ArchiveCollectives.H>
#include <SurfaceRows.H>
#include <SurfaceCollectives.H>
#include "SampleStorage.H"
#include <PeerExchange.H>
#include <PeerLayout.H>
#include <PeerPayload.H>
#include "SurfaceSupport.H"
#include "SurfelSampler.H"
#include <RefinementBoxLimits.H>
#include <AMReX_FabArrayBase.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Utility.H>
#include <utility>
#include <CaseRegion.H>
#include <climits>
#include <cstdint>
#include <array>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>
#include <AMReX_Print.H>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <stdexcept>

namespace lbm3d::surface {

struct WallGrid {
  amrex::Geometry geometry;
  amrex::BoxArray boxes;
  amrex::DistributionMapping mapping;

  bool SamePartition(amrex::FabArrayBase const& field) const {
    return field.boxArray() == boxes && field.DistributionMap() == mapping;
  }

  // Panel locations require identical physical bounds as well as cell IDs.
  bool SameGrid(amrex::FabArrayBase const& field,
                amrex::Geometry const& geom) const {
    return SamePartition(field) && geom.Domain() == geometry.Domain() &&
           std::equal(geom.ProbLo(), geom.ProbLo() + 3, geometry.ProbLo()) &&
           std::equal(geom.ProbHi(), geom.ProbHi() + 3, geometry.ProbHi());
  }
};

inline bool ValidWallRegion(CaseRegion const& r, std::string const& body) {
  return body == "rotor_" + std::to_string(r.id) &&
         r.motion.axis == RigidRotation::Point{1., 0., 0.} &&
         r.motion_level <= r.field_level;
}
inline bool ValidWallVelocity(CaseRegion const& r) {
  return r.velocity == VelocityFrame::InertialAbsolute ||
         r.velocity == VelocityFrame::CorrectedRelative;
}
inline bool HasWallIdentities(CaseRegion const& r) {
  return !r.facet_identity.empty() && !r.support_identity.empty();
}
// Facet IDs address the full EB2 lattice, even for sparse patches.
inline amrex::Box CheckedSubcellDomain(amrex::Box const& domain,
                                       int subdivisions) {
  if (!grid::CanRefine(domain, subdivisions))
    throw std::invalid_argument(
        "EB2 subcell domain exceeds AMReX index or point-count range.");
  return amrex::refine(domain, subdivisions);
}

namespace wall {
namespace pd = amrex::ParallelDescriptor;
using I = std::int64_t;
enum class Direction { Forward, Reverse };
struct Exchange {
  std::vector<int> send, recv, from, to;
  amrex::Vector<pd::Message> messages;
  explicit Exchange(std::vector<int> counts)
      : send(std::move(counts)), recv(send.size()) {
    ExchangeSurfaceCounts(send, recv);
    peer_layout::ScaleCounts(send, from, 1);
    peer_layout::ScaleCounts(recv, to, 1);
  }
  // Preserve the original rank segments, including the local copy. Return
  // cell bases through the inverse layout without reordering the keys.
  template <class T>
  void Transfer(T const* data, T* result,
                Direction direction = Direction::Forward) {
    bool const reverse = direction == Direction::Reverse;
    auto const& outgoing = reverse ? recv : send;
    auto const& incoming = reverse ? send : recv;
    auto const& source = reverse ? to : from;
    auto const& target = reverse ? from : to;
    ExchangePeerPayloads(result, messages, [&](auto visit) {
      for (int r = 0; r < int(send.size()); ++r) {
        if (outgoing[r] || incoming[r])
          visit(r, outgoing[r] ? data + source[r] : nullptr, outgoing[r],
                target[r], incoming[r]);
      }
    });
  }
};
// A flow cell belongs to exactly one block. Partition the ordered cell keys
// with regular samples, then return a row base for each occupied cell. Only
// the small splitter sample is replicated, never the global panel list.
inline std::vector<I> CellBases(std::vector<I> const& cells,
                                std::vector<I> const& counts) {
  int ranks = pd::NProcs();
  AMREX_ALWAYS_ASSERT(ranks > 1);
  constexpr int samples = 16;
  std::array<I, samples> sample{};
  for (int i = 0; i < samples; ++i)
    sample[i] =
        cells.empty() ? -1 : cells[cells.size() * (2 * i + 1) / (2 * samples)];
  std::vector<I> split(samples * size_t(ranks));
  // Keep checked AMReX collectives and the rank order of split samples.
  int const root = pd::IOProcessorNumber();
  pd::Gather(sample.data(), samples, split.data(), samples, root);
  pd::Bcast(split.data(), split.size(), root);
  std::sort(split.begin(), split.end());
  auto first = std::lower_bound(split.begin(), split.end(), I(0));
  std::vector<int> sizes(ranks);
  size_t end = 0;
  for (int r = 0; r < ranks; ++r) {
    auto prev = end;
    end = r + 1 == ranks
              ? cells.size()
              : size_t(std::lower_bound(
                           cells.begin(), cells.end(),
                           first[(split.end() - first) * (r + 1) / ranks]) -
                       cells.begin());
    sizes[r] = int(end - prev);
  }
  Exchange x(std::move(sizes));
  std::vector<I> keys(x.to.back() + x.recv.back()), lengths(keys.size());
  x.Transfer(cells.data(), keys.data());
  x.Transfer(counts.data(), lengths.data());
  std::vector<int> sorted(keys.size());
  std::iota(sorted.begin(), sorted.end(), 0);
  std::sort(sorted.begin(), sorted.end(),
            [&](int i, int j) { return keys[i] < keys[j]; });
  I base = case_io::RankBase<I>(
      std::accumulate(lengths.begin(), lengths.end(), I(0)));
  for (int i : sorted) {
    I n = lengths[i];
    lengths[i] = base;
    base += n;
  }
  std::vector<I> result(cells.size());
  x.Transfer(lengths.data(), result.data(), Direction::Reverse);
  return result;
}
} // namespace wall
// One rank owns each facet during reconstruction. Archive partitions are
// contiguous in global cell and subcell order even after changing the solver
// mapping.
class SolidSurface {
  using I = wall::I;
  int level;
  std::string name;
  std::vector<SurfelBoxData> local;
  std::vector<FacetProjection> projections;
  std::shared_ptr<SurfaceSamplingPlan> plan;
  PeerExchange route;
  // Self spans in the original row permutations. Wire buffers omit both.
  std::size_t local_send = 0, local_recv = 0, local_count = 0;
  // Describe bounds both facet counts and geometry word offsets by INT_MAX.
  std::vector<int> receive_order, send_order;
  SampleHostBuffer<Values> rows{SampleHostAllocator<Values>()};
  I first = 0;
  // Solid vertices and connectivity belong to PolygonRows. Archive rows
  // are contiguous, so only the reference frame data need to be stored.
  struct ReferencePanel {
    Point center, normal;
    double area;
  };
  static_assert(sizeof(ReferencePanel) == 7 * sizeof(double));
  std::shared_ptr<std::vector<ReferencePanel> const> reference;

public:
  SolidSurface(std::string id, int lev, std::vector<SurfelBoxData> input,
               std::vector<FacetProjection> projected = {})
      : level(lev), name(std::move(id)), local(std::move(input)),
        projections(std::move(projected)) {}
  QuadSurface Describe(std::string const& body, amrex::Box const& domain) {
    namespace pd = amrex::ParallelDescriptor;
    int ranks = pd::NProcs();
    struct Ref {
      I key;
      size_t flat;
      SurfelFacetData const* facet;
    };
    // Each record contains a fixed header and vertex triples. The MPI
    // bound uses the 12-vertex limit checked by FacetGeometryError.
    constexpr size_t header = 14;
    constexpr auto words = [](size_t faces, size_t vertices) {
      return header * faces + 3 * vertices;
    };
    size_t vertices = 0;
    std::vector<Ref> refs;
    for (auto const& box : local)
      for (auto const& facet : box.facets) {
        refs.push_back({domain.index(amrex::IntVect(facet.surfel_cell)),
                        refs.size(), &facet});
        vertices += facet.vertices.size();
      }
    static_assert(sizeof(amrex::Long) == sizeof(I));
    amrex::Long total = refs.size();
    pd::ReduceLongSum(total);
    if (!total || total > INT_MAX / int(words(1, 12)))
      throw std::runtime_error(name + " empty solid or MPI count limit");
    AMREX_ALWAYS_ASSERT(projections.empty() ||
                        projections.size() == refs.size());
    auto projection = [&](Ref const& ref) {
      if (!projections.empty())
        return projections[ref.flat];
      FacetProjection result;
      result.center = FacetCentroid(*ref.facet, &result.area);
      return result;
    };
    std::sort(refs.begin(), refs.end(), [&](Ref a, Ref b) {
      return a.key == b.key ? a.facet->subcell_id < b.facet->subcell_id
                            : a.key < b.key;
    });
    auto const range = SurfaceRows::Local(total);
    first = range.first;
    rows.resize(range.Count(), amrex::GrowthStrategy::Exact);
    send_order.reserve(refs.size());
    auto poly = std::make_shared<PolygonRows>();
    poly->body = body;
    auto panels = std::make_shared<std::vector<ReferencePanel>>(rows.size());
    amrex::Long nodes = 0;
    double area_sum = 0;
    auto append = [&](SurfelFacetData const& facet, auto& node) {
      auto const& cell = facet.surfel_cell;
      poly->cells.push_back({cell[0], cell[1], cell[2]});
      poly->subcells.push_back(facet.subcell_id);
      poly->connectivity.push_back(3);
      poly->connectivity.push_back(facet.vertices.size());
      for (auto const& v : facet.vertices) {
        poly->connectivity.push_back(node++);
        poly->points.push_back(v);
      }
    };
    if (ranks == 1) {
      // The sorted order already is the global archive order.
      poly->first_node = 0;
      poly->cells.reserve(rows.size());
      poly->subcells.reserve(rows.size());
      poly->points.reserve(vertices);
      poly->connectivity.reserve(vertices + 2 * rows.size());
      for (auto ref : refs) {
        auto const& facet = *ref.facet;
        auto& panel = (*panels)[send_order.size()];
        auto const projected = projection(ref);
        panel.center = projected.center;
        panel.area = projected.area;
        panel.normal = facet.normal;
        area_sum += panel.area;
        send_order.push_back(int(ref.flat));
        append(facet, nodes);
      }
    } else {
      std::vector<I> keys, counts;
      for (auto ref : refs) {
        if (keys.empty() || keys.back() != ref.key) {
          keys.push_back(ref.key);
          counts.push_back(0);
        }
        ++counts.back();
      }
      auto offsets = wall::CellBases(keys, counts);
      std::vector<int> sizes(ranks), values(ranks);
      int const self = pd::MyProc();
      size_t slot = 0;
      for (auto& ref : refs) {
        if (keys[slot] != ref.key)
          ++slot;
        // Replace the consumed cell key with the global archive row.
        ref.key = offsets[slot]++;
        int owner = SurfaceRows::Owner(ref.key, total, ranks);
        values[owner] += 4;
        if (owner != self)
          sizes[owner] += words(1, ref.facet->vertices.size());
      }
      std::vector<I>().swap(keys);
      std::vector<I>().swap(counts);
      std::vector<I>().swap(offsets);
      {
        wall::Exchange layout(std::move(values));
        local_send = layout.from[self] / 4;
        local_recv = layout.to[self] / 4;
        local_count = layout.send[self] / 4;
        int out = 0, in = 0;
        for (int r = 0; r < ranks; ++r) {
          if (r == self)
            continue;
          if (layout.send[r])
            route.sends.push_back({r, out, layout.send[r]});
          if (layout.recv[r])
            route.receives.push_back({r, in, layout.recv[r]});
          out += layout.send[r];
          in += layout.recv[r];
        }
        route.Reserve();
      }
      // Keep the original per-rank value order, including the self span.
      // Only remote polygons need a packed geometry record.
      receive_order.resize(rows.size());
      std::vector<SurfelFacetData const*> direct;
      direct.reserve(local_count);
      I direct_nodes = 0;
      std::vector<double> wire;
      wire.reserve(std::accumulate(sizes.begin(), sizes.end(), size_t(0)));
      for (auto const& ref : refs) {
        auto const row = ref.key;
        auto const& facet = *ref.facet;
        send_order.push_back(int(ref.flat));
        auto const [c, area] = projection(ref);
        area_sum += area;
        if (row >= first && row < first + I(rows.size())) {
          receive_order.at(local_recv + direct.size()) = int(row - first);
          (*panels)[row - first] = {c, facet.normal, area};
          direct.push_back(&facet);
          direct_nodes += facet.vertices.size();
          continue;
        }
        wire.push_back(double(row));
        wire.push_back(double(facet.vertices.size()));
        wire.push_back(area);
        wire.insert(wire.end(), c.begin(), c.end());
        wire.insert(wire.end(), facet.normal.begin(), facet.normal.end());
        for (int x : facet.surfel_cell)
          wire.push_back(x);
        wire.push_back(double(facet.subcell_id >> 32));
        wire.push_back(double(facet.subcell_id & 0xffffffffULL));
        for (auto const& v : facet.vertices)
          wire.insert(wire.end(), v.begin(), v.end());
      }
      std::vector<Ref>().swap(refs);
      AMREX_ALWAYS_ASSERT(direct.size() == local_count);
      std::vector<double> input;
      {
        wall::Exchange geometry(std::move(sizes));
        input.resize(geometry.to.back() + geometry.recv.back());
        geometry.Transfer(wire.data(), input.data());
        std::vector<double>().swap(wire);
      }
      std::vector<int> location(rows.size(), -1);
      I local_nodes = direct_nodes;
      size_t remote = 0;
      for (size_t k = 0; k < input.size();) {
        auto slot = I(input[k]) - first;
        AMREX_ALWAYS_ASSERT(location.at(slot) == -1);
        location[slot] = int(k);
        receive_order.at(remote < local_recv ? remote : remote + local_count) =
            int(slot);
        ++remote;
        auto const count = size_t(input[k + 1]);
        local_nodes += count;
        k += words(1, count);
      }
      AMREX_ALWAYS_ASSERT(remote + local_count == rows.size() &&
                          words(remote, local_nodes - direct_nodes) ==
                              input.size());
      I begin = case_io::RankBase<I>(local_nodes);
      poly->first_node = begin;
      nodes = local_nodes;
      pd::ReduceLongSum(nodes);
      poly->cells.reserve(rows.size());
      poly->subcells.reserve(rows.size());
      poly->points.reserve(local_nodes);
      poly->connectivity.reserve(local_nodes + 2 * rows.size());
      // Local references have already been sorted into archive order.
      size_t next = 0;
      for (size_t i = 0; i < location.size(); ++i) {
        if (location[i] < 0) {
          AMREX_ALWAYS_ASSERT(next < local_count &&
                              receive_order[local_recv + next] == int(i));
          append(*direct[next++], begin);
          continue;
        }
        size_t const k = size_t(location[i]);
        auto& p = (*panels)[i];
        p.area = input[k + 2];
        std::copy_n(input.data() + k + 3, 3, p.center.begin());
        std::copy_n(input.data() + k + 6, 3, p.normal.begin());
        poly->cells.push_back(
            {I(input[k + 9]), I(input[k + 10]), I(input[k + 11])});
        poly->subcells.push_back((std::uint64_t(input[k + 12]) << 32) |
                                 std::uint64_t(input[k + 13]));
        int count = int(input[k + 1]);
        poly->connectivity.push_back(3);
        poly->connectivity.push_back(count);
        for (int j = 0; j < count; ++j) {
          Point v;
          std::copy_n(input.data() + k + header + 3 * j, 3, v.begin());
          poly->connectivity.push_back(begin++);
          poly->points.push_back(v);
        }
      }
    }
    pd::ReduceRealSum(area_sum);
    amrex::AllPrint() << "FWH_SOLID surface=" << name << " body=" << body
                      << " level=" << level << " rank=" << pd::MyProc()
                      << " local_facets=" << send_order.size()
                      << " archive_rows=" << rows.size() << " total=" << total
                      << " area=" << area_sum
                      << " frame_bytes=" << panel_bytes * total << "\n";
    // Send and receive permutations are independent. Empty denotes
    // identity after geometry validation, including ranks without facets.
    auto release_identity = [](std::vector<int>& order) {
      for (size_t i = 0; i < order.size(); ++i)
        if (order[i] != int(i))
          return;
      std::vector<int>().swap(order);
    };
    release_identity(send_order);
    release_identity(receive_order);
    reference = panels;
    auto panel = [panels, start = first](I i) {
      auto const& p = panels->at(i - start);
      return Panel{i, p.center, p.normal, p.area, {}, {}};
    };
    return {name, total, nodes, {}, {}, {}, {}, std::move(panel), poly};
  }
  void Prepare(amrex::Geometry const& geom, amrex::BoxArray const& boxes,
               amrex::DistributionMapping const& mapping,
               OutputMask const& mask, std::string const& body,
               std::vector<SurfelBoxData> const& all,
               SupportSearch search = SupportSearch::Standard) {
    Prepare(geom, boxes, mapping, mask, body, &all, search);
  }
  void Prepare(amrex::Geometry const& geom, amrex::BoxArray const& boxes,
               amrex::DistributionMapping const& mapping,
               OutputMask const& mask, std::string const& body,
               std::vector<SurfelBoxData> const* all,
               SupportSearch search = SupportSearch::Standard,
               std::vector<int>* selection = nullptr,
               std::optional<std::vector<SurfaceStencil>> prepared = {},
               std::shared_ptr<SurfaceSamplingPlan>* native = nullptr) {
    plan = std::make_shared<SurfaceSamplingPlan>(MakeSurfaceSamplingPlan(
        geom, boxes, mapping, mask, level, std::move(local),
        name + " body=" + body, all, search, std::move(prepared), selection,
        projections.empty() ? nullptr : &projections));
    std::vector<FacetProjection>().swap(projections);
    // FW-H already owns PolygonRows. A native writer still needs the
    // original vertices through its first mesh, then both use only IDs.
    if (native)
      *native = plan;
    else
      plan->ReleaseVertices(boxes);
  }
  static void
  ShareFixedGrid(std::vector<std::unique_ptr<SolidSurface>> const& walls,
                 amrex::BoxArray const& boxes,
                 amrex::DistributionMapping const& mapping,
                 std::vector<int> needed) {
    std::vector<SurfaceSamplingPlan*> plans;
    for (auto const& wall : walls) {
      // Only relative velocity correction needs the centers at sample time.
      // The archive generator owns the panels through geometry I/O and restart.
      wall->reference.reset();
      plans.push_back(wall->plan.get());
    }
    ShareMomentGrid(plans, boxes, mapping, std::move(needed));
  }
  // Validate the actual selected cells before any device table upload.
  void
  CheckRegion(amrex::BoxArray const& boxes,
              std::function<bool(amrex::IntVect const&)> const& valid) const {
    std::string error;
    for (size_t b = 0; b < plan->tables.size() && error.empty(); ++b) {
      int const box = plan->tables[b].box_id;
      auto const patch = amrex::grow(boxes[box], surface_ghost_cells);
      std::visit(
          [&](auto const& offsets) {
            for (int offset : offsets) {
              auto const cell = patch.atOffset(offset);
              try {
                if (valid(cell))
                  continue;
                error = "support leaves active region";
              } catch (std::exception const& e) {
                error = std::string("support validation failed: ") + e.what();
              } catch (...) {
                error = "support validation threw an unknown exception";
              }
              error = plan->label + " box=" + std::to_string(box) + " cell=(" +
                      std::to_string(cell[0]) + "," + std::to_string(cell[1]) +
                      "," + std::to_string(cell[2]) + ") " + error;
              break;
            }
          },
          plan->tables[b].offsets);
    }
    support::CheckRanks(error);
  }
  // Called once before the first wall frame. Bound total device residency
  // on this rank and leave room for the uncached streaming path.
  static std::size_t
  CacheWalls(std::vector<std::unique_ptr<SolidSurface>> const& walls,
             CentroidBudget& budget) {
    std::size_t used = 0;
    for (auto const& wall : walls)
      used += budget.Cache(*wall->plan);
    return used;
  }
  std::size_t Cache(std::size_t budget) {
    return CacheCentroids(*plan, budget);
  }
  // The observer lends scratch to one wall at a time. Returned rows belong
  // to this surface and remain valid across samples of other surfaces.
  RowView Sample(LBM3D const& finest, OutputMask const& mask,
                 MomentFrame& frame, MomentCost& cost, WallTransfer& transfer,
                 Motion const* relative = nullptr, double phase = 0.) {
    auto fields = SampleSurfaceMoments(finest, mask, level, *plan, cost, frame);
    return Pack(fields, transfer, relative, phase);
  }
  RowView Sample(amrex::MultiFab const& moments, int step,
                 OutputMask const& mask, MomentFrame& frame, MomentCost& cost,
                 WallTransfer& transfer, Motion const* relative, double phase) {
    auto fields =
        SampleRegionMoments(moments, step, mask, level, *plan, cost, frame);
    return Pack(fields, transfer, relative, phase);
  }

private:
  RowView Pack(std::span<double const> fields, WallTransfer& transfer,
               Motion const* relative, double phase) {
    double const begin = amrex::second();
    double exchange = 0.;
    auto point = [&](size_t i) {
      return fields.data() +
             4 * (send_order.empty() ? i : size_t(send_order[i]));
    };
    auto store = [&](size_t i, double const* src) {
      auto& v = rows[receive_order.empty() ? i : receive_order[i]];
      std::copy_n(src, 4, v.begin());
      v[4] = (v[0] - 1.) / 3.;
    };
    if (wall::pd::NProcs() == 1) {
      for (size_t i = 0; i < rows.size(); ++i)
        store(i, point(i));
    } else {
      auto& scratch = transfer.scratch;
      auto const out = fields.size() / 4 - local_count;
      auto const in = rows.size() - local_count;
      if (scratch.size() < 4 * (out + in))
        scratch.resize(4 * (out + in));
      double* received = in ? scratch.data() + 4 * out : nullptr;
      double const post = amrex::second();
      int const tag = route.Begin(received);
      exchange = amrex::second() - post;
      for (size_t i = 0; i < out; ++i)
        std::copy_n(point(i < local_send ? i : i + local_count), 4,
                    scratch.data() + 4 * i);
      double const send = amrex::second();
      route.Send(scratch.data(), tag);
      exchange += amrex::second() - send;
      for (size_t i = 0; i < local_count; ++i)
        store(local_recv + i, point(local_send + i));
      double const wait = amrex::second();
      route.WaitReceives();
      exchange += amrex::second() - wait;
      for (size_t i = 0; i < in; ++i)
        store(i < local_recv ? i : i + local_count, received + 4 * i);
      double const drain = amrex::second();
      route.WaitSends();
      exchange += amrex::second() - drain;
      transfer.exchange += exchange;
    }
    // A rigid-body velocity is affine in position. The same constrained
    // fit reproduces it at the centroid. Rotate once in archive row order.
    if (relative) {
      AMREX_ALWAYS_ASSERT(reference && reference->size() == rows.size());
      double const c = std::cos(phase), s = std::sin(phase);
      int invalid = 0;
      for (std::size_t i = 0; i < rows.size(); ++i) {
        auto& v = rows[i];
        auto const& x = (*reference)[i].center;
        double const y = v[2] - relative->omega * (x[2] - relative->origin[2]);
        double const z = v[3] + relative->omega * (x[1] - relative->origin[1]);
        v[2] = c * y - s * z;
        v[3] = s * y + c * z;
        if (!std::isfinite(v[2]) || !std::isfinite(v[3]))
          invalid = 1;
      }
      amrex::ParallelDescriptor::ReduceIntMax(invalid);
      if (invalid)
        throw std::runtime_error(name + " nonfinite absolute velocity");
    }
    transfer.packing += amrex::second() - begin - exchange;
    return {name, first, rows.size(), rows.data()};
  }
};
} // namespace lbm3d::surface
#endif
