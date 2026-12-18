#ifndef LBM3D_SOLID_SURFACE_H_
#define LBM3D_SOLID_SURFACE_H_
#include "SurfaceData.H"
#include "SurfelSampler.H"
#include <AMReX_ParallelDescriptor.H>
#include <LBM3D.H>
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
  std::vector<double> Transfer(std::vector<double> const& data) const {
    std::vector<double> result(to.back() + recv.back());
    BL_MPI_REQUIRE(MPI_Alltoallv(data.data(), send.data(), from.data(),
                                 MPI_DOUBLE, result.data(), recv.data(),
                                 to.data(), MPI_DOUBLE, pd::Communicator()));
    return result;
  }
};
// A flow cell belongs to exactly one block. Partition the ordered cell keys
// with regular samples, then return a row base for each occupied cell. Only
// the small splitter sample is replicated, never the global panel list.
inline std::vector<I> CellBases(std::vector<I> const& cells,
                                std::vector<I> const& counts) {
  auto comm = pd::Communicator();
  int ranks = pd::NProcs();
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
  std::vector<std::pair<size_t, size_t>> send_order;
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
      size_t box, index;
    };
    std::vector<Ref> refs;
    for (size_t b = 0; b < local.size(); ++b)
      for (size_t j = 0; j < local[b].facets.size(); ++j)
        refs.push_back(
            {domain.index(amrex::IntVect(local[b].facets[j].surfel_cell)), b,
             j});
    I total = refs.size();
    BL_MPI_REQUIRE(
        MPI_Allreduce(MPI_IN_PLACE, &total, 1, MPI_INT64_T, MPI_SUM, comm));
    if (!total || total > INT_MAX / 50)
      throw std::runtime_error(name + " empty solid or MPI count limit");
    auto get = [&](Ref ref) -> SurfelFacetData const& {
      return local[ref.box].facets[ref.index];
    };
    std::sort(refs.begin(), refs.end(), [&](Ref a, Ref b) {
      return a.key == b.key ? get(a).subcell_id < get(b).subcell_id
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
    std::vector<double> wire;
    size_t slot = 0;
    double area_sum = 0;
    for (auto ref : refs) {
      if (keys[slot] != ref.key)
        ++slot;
      I row = offsets[slot]++;
      auto const& facet = get(ref);
      send_order.emplace_back(ref.box, ref.index);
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
                      << " area=" << area_sum << " frame_bytes=" << 40 * total
                      << "\n";
    route = std::make_unique<wall::Exchange>(values);
    auto input = wall::Exchange(sizes).Transfer(wire);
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
  std::size_t Cache(std::size_t budget) { return CacheCentroids(plan, budget); }
  RowView Sample(LBM3D const& finest, OutputMask const& mask,
                 MomentFrame& frame, MomentCost& cost, double& packing,
                 double& exchange, Motion const* relative = nullptr,
                 double phase = 0.) {
    auto fields = SampleSurfaceMoments(finest, mask, level, plan, cost, frame);
    return Pack(fields, packing, exchange, relative, phase);
  }
  RowView Sample(amrex::MultiFab const& moments, int step,
                 OutputMask const& mask, MomentCost& cost, double& packing,
                 double& exchange, Motion const* relative, double phase) {
    auto fields = SampleRegionMoments(moments, step, mask, level, plan, cost);
    return Pack(fields, packing, exchange, relative, phase);
  }

private:
  RowView Pack(std::vector<std::vector<double>> const& fields, double& packing,
               double& exchange, Motion const* relative, double phase) {
    double begin = MPI_Wtime();
    std::vector<double> send;
    send.reserve(4 * send_order.size());
    for (auto [b, i] : send_order) {
      auto point = fields[b].begin() + 4 * i;
      send.insert(send.end(), point, point + 4);
    }
    double mpi = MPI_Wtime();
    auto data = route->Transfer(send);
    double end = MPI_Wtime();
    exchange += end - mpi;
    for (size_t i = 0; i < rows.size(); ++i) {
      auto& v = rows[receive_order[i]];
      std::copy_n(data.data() + 4 * i, 4, v.begin());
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
    packing += (mpi - begin) + (MPI_Wtime() - end);
    return {name, first, rows.size(), rows.data()};
  }
};
} // namespace lbm3d::surface
#endif
