#include "DistributedSurfaceIntersection.H"
#include "DistributedRecords.H"
#include "SurfaceIntersection.H"

#include <AMReX_BLProfiler.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_ParallelDescriptor.H>
#ifdef LBM_STL_DENSE_BINS
#include <AMReX_DenseBins.H>
#endif

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace lbm3d::preprocess {
namespace {

constexpr double target_facets_per_bin = 64.0;
constexpr int maximum_bins_per_axis = 512;
constexpr double maximum_facet_span_in_bins = 8.0;

struct SpatialBins {
  SurfaceBounds bounds;
  amrex::Box layout;
  Point3 widths;

  int Index(double coordinate, int axis) const {
    double const offset = (coordinate - bounds.lower[axis]) / widths[axis];
    return static_cast<int>(
        std::clamp(offset, 0.0, double(layout.bigEnd(axis))));
  }
};

struct RoutedFacet {
  std::uint64_t bin_id;
  SurfaceTriangle triangle;
};

struct Candidate {
  std::uint64_t bin_id;
  SurfaceTriangle triangle;
  Point3 lower;
  Point3 upper;
};

Candidate MakeCandidate(RoutedFacet const& routed) {
  Candidate result{};
  result.bin_id = routed.bin_id;
  result.triangle = routed.triangle;
  result.lower = routed.triangle.geometry.vertices[0];
  result.upper = result.lower;
  for (Point3 const& vertex : routed.triangle.geometry.vertices) {
    for (int axis = 0; axis < 3; ++axis) {
      result.lower[axis] = std::min(result.lower[axis], vertex[axis]);
      result.upper[axis] = std::max(result.upper[axis], vertex[axis]);
    }
  }
  return result;
}

SpatialBins MakeBins(StlShard const& shard, SurfaceBounds const& bounds,
                     double maximum_span) {
  double extent[3]{};
  double volume = 1.0;
  for (int axis = 0; axis < 3; ++axis) {
    extent[axis] = bounds.upper[axis] - bounds.lower[axis];
    volume *= extent[axis];
  }
  double const desired_bins =
      std::max(1.0, double(shard.triangle_count) / target_facets_per_bin);
  double const nominal_width =
      std::max(std::cbrt(volume / desired_bins),
               maximum_span / maximum_facet_span_in_bins);
  if (!(nominal_width > 0.0) || !std::isfinite(nominal_width)) {
    throw std::invalid_argument("STL bounds cannot define spatial bins.");
  }
  SpatialBins bins{bounds, {}, {}};
  amrex::IntVect counts;
  for (int axis = 0; axis < 3; ++axis) {
    counts[axis] =
        static_cast<int>(std::clamp(std::ceil(extent[axis] / nominal_width),
                                    1.0, double(maximum_bins_per_axis)));
    bins.widths[axis] = extent[axis] / counts[axis];
  }
  // The same zero-based, x-fast layout numbers routed and shared bins.
  bins.layout = amrex::Box(amrex::IntVect(0), counts - 1);
  return bins;
}

// Keep the x sweep and tie-breaking identical in both implementations.
bool Before(Candidate const& a, Candidate const& b) {
  return std::tie(a.bin_id, a.lower[0], a.triangle.id) <
         std::tie(b.bin_id, b.lower[0], b.triangle.id);
}

std::vector<Candidate> RouteCandidates(StlShard const& shard,
                                       SpatialBins const& bins,
                                       RecordExchangeWorkspace& all_ranks) {
  int const ranks = amrex::ParallelDescriptor::NProcs();
  RecordBuffers outgoing(ranks);
  for (SurfaceTriangle const& triangle : shard.triangles) {
    Candidate const candidate = MakeCandidate({0, triangle});
    amrex::IntVect first, last;
    for (int axis = 0; axis < 3; ++axis) {
      first[axis] = bins.Index(candidate.lower[axis], axis);
      last[axis] = bins.Index(candidate.upper[axis], axis);
    }
    amrex::Box const touched(first, last);
    for (amrex::BoxIterator it(touched); it.ok(); ++it) {
      std::uint64_t const bin_id = bins.layout.index(it());
      AppendRecord(outgoing[bin_id % ranks], RoutedFacet{bin_id, triangle});
    }
  }
  std::vector<Candidate> candidates;
  all_ranks.ExchangeAndConsume(
      std::move(outgoing), [&](ReceivedByteChunks const& received) {
        candidates.reserve(received.bytes.size() / sizeof(RoutedFacet));
        received.ForEach<RoutedFacet>(
            [&](RoutedFacet const& facet, int) {
              candidates.push_back(MakeCandidate(facet));
            },
            "Incomplete STL intersection candidate.");
      });
  return candidates;
}

template <class Sweep>
void SweepBins(std::vector<Candidate>& values, SpatialBins const& bins,
               Sweep const& sweep) {
#ifdef LBM_STL_DENSE_BINS
  // Routing uses global_bin % ranks. The quotient is a compact local bin.
  int const ranks = amrex::ParallelDescriptor::NProcs();
  std::uint64_t const count = bins.layout.numPts();
  auto const local = (count + ranks - 1) / ranks;
  bool const active =
      values.size() >= local &&
      values.size() <= std::size_t(std::numeric_limits<int>::max());
  std::fprintf(stderr,
               "SPATIAL_BINS kind=stl rank=%d candidates=%zu active=%d\n",
               amrex::ParallelDescriptor::MyProc(), values.size(), int(active));
  if (active) {
    amrex::DenseBins<Candidate> grouped;
    {
      BL_PROFILE("LBM.GroupStlCandidates");
      grouped.build(amrex::BinPolicy::Serial, int(values.size()), values.data(),
                    int(local), [ranks](Candidate const& c) {
                      return int(c.bin_id / ranks);
                    });
      auto* order = grouped.permutationPtr();
      auto const* starts = grouped.offsetsPtr();
      for (int i = 0; i < int(local); ++i)
        std::sort(order + starts[i], order + starts[i + 1],
                  [&](int a, int b) { return Before(values[a], values[b]); });
    }
    // Visit the bin ranges directly. Only indices move, never the facets.
    auto const* order = grouped.permutationPtr();
    auto const* starts = grouped.offsetsPtr();
    for (int i = 0; i < int(local); ++i)
      sweep(starts[i], starts[i + 1], [&](std::size_t j) -> Candidate const& {
        return values[order[j]];
      });
    return;
  }
#else
  (void)bins;
#endif
  {
    BL_PROFILE("LBM.GroupStlCandidates");
    std::sort(values.begin(), values.end(), Before);
  }
  for (std::size_t first = 0; first < values.size();) {
    std::size_t last = first + 1;
    while (last < values.size() && values[last].bin_id == values[first].bin_id)
      ++last;
    sweep(first, last,
          [&](std::size_t j) -> Candidate const& { return values[j]; });
    first = last;
  }
}

} // namespace

void ValidateDistributedSurfaceIntersections(StlShard const& shard,
                                             SurfaceBounds const& bounds) {
  double maximum_span = 0.0;
  for (SurfaceTriangle const& triangle : shard.triangles) {
    Candidate const candidate = MakeCandidate({0, triangle});
    for (int axis = 0; axis < 3; ++axis) {
      maximum_span =
          std::max(maximum_span, candidate.upper[axis] - candidate.lower[axis]);
    }
  }
  amrex::ParallelDescriptor::ReduceRealMax(maximum_span);
  ValidateDistributedSurfaceIntersections(shard, bounds, maximum_span);
}

void ValidateDistributedSurfaceIntersections(StlShard const& shard,
                                             SurfaceBounds const& bounds,
                                             double maximum_span) {
  RecordExchangeWorkspace all_ranks;
  ValidateDistributedSurfaceIntersections(shard, bounds, maximum_span,
                                          all_ranks);
}

void ValidateDistributedSurfaceIntersections(
    StlShard const& shard, SurfaceBounds const& bounds, double maximum_span,
    RecordExchangeWorkspace& all_ranks) {
  BL_PROFILE("LBM.ValidateStlIntersections");
  MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();
  auto const bins = MakeBins(shard, bounds, maximum_span);
  auto candidates = RouteCandidates(shard, bins, all_ranks);
  std::array<std::uint64_t, 2> best{std::numeric_limits<std::uint64_t>::max(),
                                    std::numeric_limits<std::uint64_t>::max()};
  Point3 location{};
  auto sweep = [&](std::size_t first, std::size_t last, auto const& at) {
    for (std::size_t i = first; i < last; ++i) {
      Candidate const& a = at(i);
      for (std::size_t j = i + 1; j < last; ++j) {
        Candidate const& b = at(j);
        if (b.lower[0] > a.upper[0])
          break;
        if (a.triangle.id == b.triangle.id || a.upper[1] < b.lower[1] ||
            b.upper[1] < a.lower[1] || a.upper[2] < b.lower[2] ||
            b.upper[2] < a.lower[2]) {
          continue;
        }
        // Both closed AABBs were routed to every touched bin. Their
        // intersection's lower corner selects one common bin on one rank.
        auto first_common = [&](int d) {
          return bins.Index(std::max(a.lower[d], b.lower[d]), d);
        };
        amrex::IntVect const common(first_common(0), first_common(1),
                                    first_common(2));
        if (static_cast<std::uint64_t>(bins.layout.index(common)) != a.bin_id)
          continue;
        std::array<std::uint64_t, 2> const pair{
            std::min(a.triangle.id, b.triangle.id),
            std::max(a.triangle.id, b.triangle.id)};
        if (pair < best && TrianglesOverlapBeyondSharedBoundary(
                               a.triangle.geometry, b.triangle.geometry)) {
          best = pair;
          for (int axis = 0; axis < 3; ++axis) {
            location[axis] = 0.5 * (std::max(a.lower[axis], b.lower[axis]) +
                                    std::min(a.upper[axis], b.upper[axis]));
          }
        }
      }
    }
  };
  SweepBins(candidates, bins, sweep);
  std::uint64_t global_first = 0;
  BL_MPI_REQUIRE(
      MPI_Allreduce(&best[0], &global_first, 1, MPI_UINT64_T, MPI_MIN, comm));
  if (global_first == std::numeric_limits<std::uint64_t>::max()) {
    return;
  }
  std::uint64_t const local_second =
      best[0] == global_first ? best[1]
                              : std::numeric_limits<std::uint64_t>::max();
  std::uint64_t global_second = 0;
  BL_MPI_REQUIRE(MPI_Allreduce(&local_second, &global_second, 1, MPI_UINT64_T,
                               MPI_MIN, comm));
  int const rank = amrex::ParallelDescriptor::MyProc();
  int const local_owner =
      best == std::array<std::uint64_t, 2>{global_first, global_second}
          ? rank
          : std::numeric_limits<int>::max();
  int owner = local_owner;
  amrex::ParallelDescriptor::ReduceIntMin(owner);
  amrex::ParallelDescriptor::Bcast(location.data(), 3, owner, comm);
  std::ostringstream message;
  message << std::setprecision(17) << "STL facets " << global_first << " and "
          << global_second << " intersect near (" << location[0] << ", "
          << location[1] << ", " << location[2] << ").";
  throw std::invalid_argument(message.str());
}

} // namespace lbm3d::preprocess
