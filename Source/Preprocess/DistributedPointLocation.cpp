#include "DistributedPointLocation.H"
#include "DistributedRecords.H"

#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace lbm3d::preprocess {
namespace {

constexpr double target_facets_per_bin = 64.0;
constexpr double maximum_facet_span_in_bins = 8.0;
constexpr int maximum_bins_per_axis = 512;

struct RoutedFacet {
  std::uint64_t bin_id;
  SurfaceTriangle triangle;
};

struct Query {
  std::uint64_t bin_id;
  std::uint64_t index;
  Point3 point;
};

struct Reply {
  std::uint64_t index;
  char state;
};

std::array<Point3, 2> TriangleBounds(Triangle const& triangle) {
  std::array<Point3, 2> bounds{triangle.vertices[0], triangle.vertices[0]};
  for (Point3 const& vertex : triangle.vertices) {
    for (int axis = 0; axis < 3; ++axis) {
      bounds[0][axis] = std::min(bounds[0][axis], vertex[axis]);
      bounds[1][axis] = std::max(bounds[1][axis], vertex[axis]);
    }
  }
  return bounds;
}

long double Cross2(long double ay, long double az, long double by,
                   long double bz) {
  return ay * bz - az * by;
}

// 0 outside, 1 inside, 2 ambiguous. Projected edge contacts and ray hits on
// the surface are not silently assigned an inside/outside state.
template <typename BinnedFacet>
char LocateInBin(Point3 const& point, std::vector<BinnedFacet> const& facets,
                 std::size_t first, std::size_t last) {
  std::uint64_t crossings = 0;
  for (std::size_t candidate = first; candidate < last; ++candidate) {
    Triangle const& triangle = facets[candidate].triangle.geometry;
    std::array<long double, 3> y{};
    std::array<long double, 3> z{};
    for (int vertex = 0; vertex < 3; ++vertex) {
      y[vertex] =
          static_cast<long double>(triangle.vertices[vertex][1]) - point[1];
      z[vertex] =
          static_cast<long double>(triangle.vertices[vertex][2]) - point[2];
    }
    long double const area =
        Cross2(y[1] - y[0], z[1] - z[0], y[2] - y[0], z[2] - z[0]);
    if (area == 0.0L) {
      continue;
    }
    std::array<long double, 3> const weights{
        Cross2(y[1], z[1], y[2], z[2]) / area,
        Cross2(y[2], z[2], y[0], z[0]) / area,
        Cross2(y[0], z[0], y[1], z[1]) / area};
    bool outside = false;
    bool boundary = false;
    for (long double const weight : weights) {
      outside = outside || weight < 0.0L;
      boundary = boundary || weight == 0.0L;
    }
    if (outside) {
      continue;
    }
    long double x = 0.0L;
    for (int vertex = 0; vertex < 3; ++vertex) {
      x += weights[vertex] * triangle.vertices[vertex][0];
    }
    if (x < point[0]) {
      continue;
    }
    if (boundary || x == point[0]) {
      return 2;
    }
    ++crossings;
  }
  return static_cast<char>(crossings % 2);
}

} // namespace

DistributedSolidPointLocation::DistributedSolidPointLocation(
    StlShard const& shard, SurfaceBounds const& bounds)
    : m_bounds(bounds) {
  MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();
  int const ranks = amrex::ParallelDescriptor::NProcs();
  double const area =
      (bounds.upper[1] - bounds.lower[1]) * (bounds.upper[2] - bounds.lower[2]);
  double local_span = 0.0;
  for (SurfaceTriangle const& triangle : shard.triangles) {
    auto const triangle_bounds = TriangleBounds(triangle.geometry);
    for (int axis = 1; axis < 3; ++axis) {
      local_span = std::max(local_span, triangle_bounds[1][axis] -
                                            triangle_bounds[0][axis]);
    }
  }
  double maximum_span = 0.0;
  BL_MPI_REQUIRE(
      MPI_Allreduce(&local_span, &maximum_span, 1, MPI_DOUBLE, MPI_MAX, comm));
  double const desired_bins =
      std::max(1.0, double(shard.triangle_count) / target_facets_per_bin);
  double const nominal_width =
      std::max(std::sqrt(area / desired_bins),
               maximum_span / maximum_facet_span_in_bins);
  if (!(nominal_width > 0.0) || !std::isfinite(nominal_width)) {
    throw std::invalid_argument(
        "STL bounds cannot define point-location bins.");
  }
  for (int axis = 1; axis < 3; ++axis) {
    double const extent = bounds.upper[axis] - bounds.lower[axis];
    m_counts[axis - 1] = static_cast<int>(std::clamp(
        std::ceil(extent / nominal_width), 1.0, double(maximum_bins_per_axis)));
    m_widths[axis - 1] = extent / m_counts[axis - 1];
  }
  std::vector<std::vector<char>> outgoing(ranks);
  for (SurfaceTriangle const& triangle : shard.triangles) {
    auto const triangle_bounds = TriangleBounds(triangle.geometry);
    std::array<int, 2> first{};
    std::array<int, 2> last{};
    for (int axis = 1; axis < 3; ++axis) {
      first[axis - 1] = static_cast<int>(std::clamp(
          (triangle_bounds[0][axis] - bounds.lower[axis]) / m_widths[axis - 1],
          0.0, double(m_counts[axis - 1] - 1)));
      last[axis - 1] = static_cast<int>(std::clamp(
          (triangle_bounds[1][axis] - bounds.lower[axis]) / m_widths[axis - 1],
          0.0, double(m_counts[axis - 1] - 1)));
    }
    for (int z = first[1]; z <= last[1]; ++z) {
      for (int y = first[0]; y <= last[0]; ++y) {
        std::uint64_t const bin_id =
            static_cast<std::uint64_t>(z) * m_counts[0] + y;
        AppendRecord(outgoing[bin_id % ranks], RoutedFacet{bin_id, triangle});
      }
    }
  }
  auto const received = ExchangeByteChunks(std::move(outgoing));
  m_facets.reserve(received.bytes.size() / sizeof(RoutedFacet));
  for (int sender = 0; sender < ranks; ++sender) {
    std::size_t cursor = received.offsets[sender];
    std::size_t const end = received.offsets[sender + 1];
    while (cursor < end) {
      RoutedFacet const record =
          ReadRecord<RoutedFacet>(received.bytes, cursor, end);
      m_facets.push_back({record.bin_id, record.triangle});
    }
  }
  std::sort(m_facets.begin(), m_facets.end(),
            [](BinnedFacet const& a, BinnedFacet const& b) {
              return std::tie(a.bin_id, a.triangle.id) <
                     std::tie(b.bin_id, b.triangle.id);
            });
}

std::uint64_t DistributedSolidPointLocation::BinId(Point3 const& point) const {
  std::array<int, 2> index{};
  for (int axis = 1; axis < 3; ++axis) {
    index[axis - 1] = static_cast<int>(
        std::clamp((point[axis] - m_bounds.lower[axis]) / m_widths[axis - 1],
                   0.0, double(m_counts[axis - 1] - 1)));
  }
  return static_cast<std::uint64_t>(index[1]) * m_counts[0] + index[0];
}

std::vector<char> DistributedSolidPointLocation::Locate(
    std::vector<Point3> const& local_points) const {
  MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();
  int const ranks = amrex::ParallelDescriptor::NProcs();
  std::vector<char> states(local_points.size(), 0);
  std::vector<std::vector<char>> outgoing(ranks);
  for (std::size_t index = 0; index < local_points.size(); ++index) {
    Point3 const& point = local_points[index];
    if (point[0] > m_bounds.upper[0] || point[1] < m_bounds.lower[1] ||
        point[1] > m_bounds.upper[1] || point[2] < m_bounds.lower[2] ||
        point[2] > m_bounds.upper[2]) {
      continue;
    }
    std::uint64_t const bin_id = BinId(point);
    AppendRecord(outgoing[bin_id % ranks], Query{bin_id, index, point});
  }
  auto const requests = ExchangeByteChunks(std::move(outgoing));
  std::vector<std::vector<char>> replies(ranks);
  for (int sender = 0; sender < ranks; ++sender) {
    std::size_t cursor = requests.offsets[sender];
    std::size_t const end = requests.offsets[sender + 1];
    while (cursor < end) {
      Query const query = ReadRecord<Query>(requests.bytes, cursor, end);
      auto const first =
          std::lower_bound(m_facets.begin(), m_facets.end(), query.bin_id,
                           [](BinnedFacet const& facet, std::uint64_t bin_id) {
                             return facet.bin_id < bin_id;
                           });
      auto const last =
          std::upper_bound(first, m_facets.end(), query.bin_id,
                           [](std::uint64_t bin_id, BinnedFacet const& facet) {
                             return bin_id < facet.bin_id;
                           });
      Reply const reply{
          query.index,
          LocateInBin(query.point, m_facets,
                      static_cast<std::size_t>(first - m_facets.begin()),
                      static_cast<std::size_t>(last - m_facets.begin()))};
      AppendRecord(replies[sender], reply);
    }
  }
  auto const received = ExchangeByteChunks(std::move(replies));
  for (int sender = 0; sender < ranks; ++sender) {
    std::size_t cursor = received.offsets[sender];
    std::size_t const end = received.offsets[sender + 1];
    while (cursor < end) {
      Reply const reply = ReadRecord<Reply>(received.bytes, cursor, end);
      if (reply.index >= states.size()) {
        throw std::runtime_error("Point-location reply has invalid index.");
      }
      states[reply.index] = reply.state;
    }
  }
  std::uint64_t local_bad = std::numeric_limits<std::uint64_t>::max();
  for (std::size_t index = 0; index < states.size(); ++index) {
    if (states[index] == 2) {
      local_bad = index;
      break;
    }
  }
  int const rank = amrex::ParallelDescriptor::MyProc();
  int const local_owner = local_bad == std::numeric_limits<std::uint64_t>::max()
                              ? std::numeric_limits<int>::max()
                              : rank;
  int owner = 0;
  BL_MPI_REQUIRE(
      MPI_Allreduce(&local_owner, &owner, 1, MPI_INT, MPI_MIN, comm));
  if (owner != std::numeric_limits<int>::max()) {
    Point3 point{};
    if (owner == rank) {
      point = local_points[local_bad];
    }
    BL_MPI_REQUIRE(MPI_Bcast(point.data(), 3, MPI_DOUBLE, owner, comm));
    std::ostringstream message;
    message << std::setprecision(17) << "STL point location is ambiguous at ("
            << point[0] << ", " << point[1] << ", " << point[2]
            << "); refine the grid or resolve surface contact.";
    throw std::invalid_argument(message.str());
  }
  return states;
}

} // namespace lbm3d::preprocess
