#ifndef LBM3D_SOLID_SURFACE_H_
#define LBM3D_SOLID_SURFACE_H_
#include "SurfaceData.H"
#include "SurfelSampler.H"
#include <AMReX_ParallelDescriptor.H>
#include <utility>
#include <AMReX_Print.H>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <stdexcept>

namespace lbm3d::surface {
namespace wall {
namespace pd = amrex::ParallelDescriptor;
using I = std::int64_t;
struct Exchange {
  std::vector<int> send, recv, from, to;
  explicit Exchange(std::vector<int> counts)
      : send(std::move(counts)), recv(send.size()), from(send.size()),
        to(send.size()) {
    BL_MPI_REQUIRE(MPI_Alltoall(send.data(), 1, MPI_INT, recv.data(), 1,
                                MPI_INT, pd::Communicator()));
    auto prefix = [](auto const& n, auto& starts) {
      AMREX_ALWAYS_ASSERT(std::accumulate(n.begin(), n.end(), I(0)) <= INT_MAX);
      std::exclusive_scan(n.begin(), n.end(), starts.begin(), 0);
    };
    prefix(send, from);
    prefix(recv, to);
  }
  // Blocking exchange of disjoint double ranges in precomputed peer order.
  void Transfer(double const* data, double* result) const {
    BL_MPI_REQUIRE(MPI_Alltoallv(data, send.data(), from.data(), MPI_DOUBLE,
                                 result, recv.data(), to.data(), MPI_DOUBLE,
                                 pd::Communicator()));
  }
};
// A flow cell belongs to exactly one block. Partition the ordered cell keys
// with regular samples, then return a row base for each occupied cell. Only
// the small splitter sample is replicated, never the global panel list.
inline std::vector<I> CellBases(std::vector<I> const& cells,
                                std::vector<I> const& counts) {
  auto comm = pd::Communicator();
  int ranks = pd::NProcs();
  if (ranks == 1) {
    std::vector<I> offsets(counts.size());
    std::exclusive_scan(counts.begin(), counts.end(), offsets.begin(), I(0));
    return offsets;
  }
  constexpr int samples = 16;
  std::array<I, samples> sample{};
  for (int i = 0; i < samples; ++i)
    sample[i] =
        cells.empty() ? -1 : cells[cells.size() * (2 * i + 1) / (2 * samples)];
  std::vector<I> split(samples * size_t(ranks));
  BL_MPI_REQUIRE(MPI_Allgather(sample.data(), samples, MPI_INT64_T,
                               split.data(), samples, MPI_INT64_T, comm));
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
  auto transfer = [&](auto const& in, auto& out) {
    BL_MPI_REQUIRE(MPI_Alltoallv(in.data(), x.send.data(), x.from.data(),
                                 MPI_INT64_T, out.data(), x.recv.data(),
                                 x.to.data(), MPI_INT64_T, comm));
  };
  transfer(cells, keys);
  transfer(counts, lengths);
  std::vector<int> sorted(keys.size());
  std::iota(sorted.begin(), sorted.end(), 0);
  std::sort(sorted.begin(), sorted.end(),
            [&](int i, int j) { return keys[i] < keys[j]; });
  I size = std::accumulate(lengths.begin(), lengths.end(), I(0)), base = 0;
  BL_MPI_REQUIRE(MPI_Exscan(&size, &base, 1, MPI_INT64_T, MPI_SUM, comm));
  if (!pd::MyProc())
    base = 0;
  for (int i : sorted) {
    I n = lengths[i];
    lengths[i] = base;
    base += n;
  }
  std::vector<I> result(cells.size());
  BL_MPI_REQUIRE(MPI_Alltoallv(lengths.data(), x.recv.data(), x.to.data(),
                               MPI_INT64_T, result.data(), x.send.data(),
                               x.from.data(), MPI_INT64_T, comm));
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
  SurfaceSamplingPlan plan;
  std::unique_ptr<wall::Exchange> route;
  std::vector<int> receive_order;
  std::vector<size_t> send_order;
  std::vector<Values> rows;
  I first = 0;
  std::shared_ptr<std::vector<Panel> const> reference;

public:
  SolidSurface(std::string id, int lev, std::vector<SurfelBoxData> input)
      : level(lev), name(std::move(id)), local(std::move(input)) {}
  QuadSurface Describe(std::string const& body, amrex::Box const& domain) {
    namespace pd = amrex::ParallelDescriptor;
    auto comm = pd::Communicator();
    int ranks = pd::NProcs();
    struct Ref {
      I key;
      size_t flat;
      SurfelFacetData const* facet;
    };
    std::vector<Ref> refs;
    for (auto const& box : local)
      for (auto const& facet : box.facets)
        refs.push_back({domain.index(amrex::IntVect(facet.surfel_cell)),
                        refs.size(), &facet});
    I total = refs.size();
    BL_MPI_REQUIRE(
        MPI_Allreduce(MPI_IN_PLACE, &total, 1, MPI_INT64_T, MPI_SUM, comm));
    if (!total || total > INT_MAX / 50)
      throw std::runtime_error(name + " empty solid or MPI count limit");
    std::sort(refs.begin(), refs.end(), [&](Ref a, Ref b) {
      return a.key == b.key ? a.facet->subcell_id < b.facet->subcell_id
                            : a.key < b.key;
    });
    std::vector<I> keys, counts;
    for (auto ref : refs) {
      if (keys.empty() || keys.back() != ref.key) {
        keys.push_back(ref.key);
        counts.push_back(0);
      }
      ++counts.back();
    }
    auto offsets = wall::CellBases(keys, counts);
    first = total * pd::MyProc() / ranks;
    rows.resize(total * (pd::MyProc() + 1) / ranks - first);
    std::vector<int> sizes(ranks), values(ranks);
    send_order.reserve(refs.size());
    receive_order.reserve(rows.size());
    std::vector<double> wire;
    size_t slot = 0;
    double area_sum = 0;
    for (auto ref : refs) {
      if (keys[slot] != ref.key)
        ++slot;
      I row = offsets[slot]++;
      auto const& facet = *ref.facet;
      send_order.push_back(ref.flat);
      int owner = ((row + 1) * ranks - 1) / total;
      double area = 0;
      auto c = FacetCentroid(facet, &area);
      area_sum += area;
      sizes[owner] += 14 + 3 * facet.vertices.size();
      values[owner] += 4;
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
    BL_MPI_REQUIRE(
        MPI_Allreduce(MPI_IN_PLACE, &area_sum, 1, MPI_DOUBLE, MPI_SUM, comm));
    amrex::AllPrint() << "FWH_SOLID surface=" << name << " body=" << body
                      << " level=" << level << " rank=" << pd::MyProc()
                      << " local_facets=" << refs.size()
                      << " archive_rows=" << rows.size() << " total=" << total
                      << " area=" << area_sum
                      << " frame_bytes=" << panel_bytes * total << "\n";
    auto input = std::move(wire);
    if (ranks > 1) {
      route = std::make_unique<wall::Exchange>(std::move(values));
      wall::Exchange geometry(std::move(sizes));
      std::vector<double> received(geometry.to.back() + geometry.recv.back());
      geometry.Transfer(input.data(), received.data());
      input.swap(received);
    }
    auto poly = std::make_shared<PolygonRows>();
    poly->body = body;
    auto panels = std::make_shared<std::vector<Panel>>(rows.size());
    std::vector<size_t> location(rows.size(), SIZE_MAX);
    for (size_t k = 0; k < input.size();) {
      auto slot = I(input[k]) - first;
      AMREX_ALWAYS_ASSERT(location.at(slot) == SIZE_MAX);
      location[slot] = k;
      receive_order.push_back(slot);
      k += 14 + 3 * size_t(input[k + 1]);
    }
    AMREX_ALWAYS_ASSERT(receive_order.size() == rows.size());
    I nodes = 0;
    for (auto k : location)
      nodes += I(input[k + 1]);
    I begin = 0;
    BL_MPI_REQUIRE(MPI_Exscan(&nodes, &begin, 1, MPI_INT64_T, MPI_SUM, comm));
    if (!pd::MyProc())
      begin = 0;
    poly->first_node = begin;
    BL_MPI_REQUIRE(
        MPI_Allreduce(MPI_IN_PLACE, &nodes, 1, MPI_INT64_T, MPI_SUM, comm));
    for (size_t i = 0; i < location.size(); ++i) {
      auto k = location[i];
      auto& p = (*panels)[i];
      p.row = first + i;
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
        std::copy_n(input.data() + k + 14 + 3 * j, 3, v.begin());
        poly->connectivity.push_back(begin++);
        poly->points.push_back(v);
      }
    }
    reference = panels;
    return {
        name,  total,
        nodes, {},
        {},    {},
        {},    [panels, start = first](I i) {return panels->at(i-start); },
        poly};
  }
  void Prepare(amrex::Geometry const& geom, amrex::BoxArray const& boxes,
               amrex::DistributionMapping const& mapping,
               OutputMask const& mask, std::string const& body,
               std::vector<SurfelBoxData> const& all,
               SupportSearch search = SupportSearch::Standard) {
    plan = MakeSurfaceSamplingPlan(geom, boxes, mapping, mask, level,
                                   std::move(local), name + " body=" + body,
                                   &all, search);
  }
  static void
  ShareFixedGrid(std::vector<std::unique_ptr<SolidSurface>> const& walls,
                 amrex::BoxArray const& boxes,
                 amrex::DistributionMapping const& mapping) {
    std::vector<SurfaceSamplingPlan*> plans;
    for (auto const& wall : walls)
      plans.push_back(&wall->plan);
    ShareMomentGrid(plans, boxes, mapping);
  }
  // Validate the actual selected cells before any device table upload.
  void
  CheckRegion(amrex::BoxArray const& boxes,
              std::function<bool(amrex::IntVect const&)> const& valid) const {
    int bad = 0;
    for (size_t b = 0; b < plan.facets.size(); ++b) {
      auto patch =
          amrex::grow(boxes[plan.facets[b].box_id], surface_ghost_cells);
      for (int offset : plan.tables[b].offsets)
        if (!valid(patch.atOffset(offset)))
          bad = 1;
    }
    amrex::ParallelDescriptor::ReduceIntMax(bad);
    if (bad)
      throw std::runtime_error(name + " support leaves active region");
  }
  // Called once before the first wall frame. Bound total device residency
  // on this rank and leave room for the uncached streaming path.
  static std::size_t
  CacheWalls(std::vector<std::unique_ptr<SolidSurface>> const& walls) {
    auto const budget = std::min<std::size_t>(
        32u << 20, amrex::Gpu::Device::freeMemAvailable() / 64);
    std::size_t used = 0;
    for (auto const& wall : walls)
      used += wall->Cache(budget - used);
    return used;
  }
  std::size_t Cache(std::size_t budget) { return CacheCentroids(plan, budget); }
  // The observer lends scratch to one wall at a time. Returned rows belong
  // to this surface and remain valid across samples of other surfaces.
  RowView Sample(LBM3D const& finest, OutputMask const& mask,
                 MomentFrame& frame, MomentCost& cost, WallTransfer& transfer,
                 Motion const* relative = nullptr, double phase = 0.) {
    auto fields = SampleSurfaceMoments(finest, mask, level, plan, cost, frame);
    return Pack(fields, transfer, relative, phase);
  }
  RowView Sample(amrex::MultiFab const& moments, int step,
                 OutputMask const& mask, MomentFrame& frame, MomentCost& cost,
                 WallTransfer& transfer, Motion const* relative, double phase) {
    auto fields =
        SampleRegionMoments(moments, step, mask, level, plan, cost, frame);
    return Pack(fields, transfer, relative, phase);
  }

private:
  RowView Pack(std::span<double const> fields, WallTransfer& transfer,
               Motion const* relative, double phase) {
    double begin = MPI_Wtime();
    // No route is needed on one rank. For MPI keep the high-water mark
    // across frames, including empty senders and empty archive owners.
    double mpi = begin, end = begin;
    double const* received = nullptr;
    auto point = [&](size_t i) { return fields.data() + 4 * send_order[i]; };
    if (route) {
      auto& scratch = transfer.scratch;
      auto const count = 4 * (send_order.size() + rows.size());
      if (scratch.size() < count)
        scratch.resize(count);
      auto* data =
          rows.empty() ? nullptr : scratch.data() + 4 * send_order.size();
      for (size_t i = 0; i < send_order.size(); ++i)
        std::copy_n(point(i), 4, scratch.data() + 4 * i);
      mpi = MPI_Wtime();
      route->Transfer(send_order.empty() ? nullptr : scratch.data(), data);
      end = MPI_Wtime();
      transfer.exchange += end - mpi;
      received = data;
    }
    for (size_t i = 0; i < rows.size(); ++i) {
      auto& v = rows[receive_order[i]];
      std::copy_n(received ? received + 4 * i : point(i), 4, v.begin());
      v[4] = (v[0] - 1.) / 3.;
    }
    // A rigid-body velocity is affine in position. The same constrained
    // fit reproduces it at the centroid. Rotate once in archive row order.
    if (relative) {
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
    transfer.packing += (mpi - begin) + (MPI_Wtime() - end);
    return {name, first, rows.size(), rows.data()};
  }
};
} // namespace lbm3d::surface
#endif
