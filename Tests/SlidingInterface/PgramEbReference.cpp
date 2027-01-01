// E1: compare geometric support, not the fixed-wall scattering law, with T69.
// A single CPU rank keeps build costs separate from communication and I/O.
#include <EbTestRuntime.H>
#include <EbTransport.H>
#include <PgramGeometry.H>

#include <AMReX_BoxIterator.H>
#include <AMReX_EB2.H>
#include <AMReX_EB2_IF_Plane.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <stdexcept>
#include <vector>

namespace {
using namespace amrex;
using namespace lbm3d::d3q19;
using lbm3d::case_io::TransportMoment;
using lbm3d::preprocess::CheckEbRow;
using lbm3d::preprocess::EbTransportCell;
using lbm3d::preprocess::EbTransportView;
namespace pg = lbm3d::sliding::pgram;
using Clock = std::chrono::steady_clock;

constexpr int extent = 12;
constexpr lbm3d::case_io::Point3 width{1., 1., 1.};

double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

TransportMoment local(pg::Moments const& m) {
  return {m.volume, {m.first.x, m.first.y, m.first.z}};
}

struct Row {
  TransportMoment total{};
  int count = 0;
  void add(TransportMoment const& m) {
    ++count;
    total.volume += m.volume;
    for (int d = 0; d < 3; ++d)
      total.first_moment[d] += m.first_moment[d];
  }
};

struct Difference {
  double volume = 0, first = 0, volume_sum = 0, first_sum = 0;
  void observe(TransportMoment const& a, TransportMoment const& b) {
    double const v = std::abs(a.volume - b.volume);
    volume = std::max(volume, v);
    volume_sum += v;
    for (int d = 0; d < 3; ++d) {
      double const e = std::abs(a.first_moment[d] - b.first_moment[d]);
      first = std::max(first, e);
      first_sum += e;
    }
    if (!std::isfinite(volume_sum + first_sum))
      throw std::runtime_error("E1 non-finite moment");
  }
};

struct Support {
  TransportMoment fluid;
  std::array<TransportMoment, ndir> direct, hit;
};

void compare(bool tilted, double sign, int subdivisions) {
  Box const domain(IntVect(0), IntVect(extent - 1));
  Box const interior = amrex::grow(domain, -1);
  RealBox const physical({0., 0., 0.}, {extent, extent, extent});
  Geometry const fine(amrex::refine(domain, subdivisions), physical, 0,
                      {0, 0, 0});
  BoxArray const boxes(fine.Domain());
  DistributionMapping const mapping(boxes);
  RealArray const point{6.25, 6., 6.};
  RealArray const normal{sign, tilted ? .5 * sign : 0.,
                         tilted ? -.25 * sign : 0.};
  int const levels = subdivisions == 2 ? 1 : 2;
  auto start = Clock::now();
  EB2::Build(EB2::makeShop(EB2::PlaneIF(point, normal)), fine, levels, levels);
  auto factory = makeEBFabFactory(fine, boxes, mapping,
                                  {subdivisions, subdivisions, subdivisions},
                                  EBSupport::full);
  double const geometry_ms = elapsed(start);
  double view_ms = 0, build_ms = 0;
  std::vector<EbTransportCell> eb(domain.numPts());
  for (MFIter tile(factory->getVolFrac()); tile.isValid(); ++tile) {
    start = Clock::now();
    EbTransportView const view(*factory, tile, subdivisions);
    view_ms += elapsed(start);
    start = Clock::now();
    for (BoxIterator it(view.ValidBox()); it.ok(); ++it)
      eb[domain.index(it())] = view.Build(it());
    build_ms += elapsed(start);
  }

  // Center both methods at the source lower corner. Under a whole lattice
  // hop the direct first moment has identical coordinates at the target.
  pg::Vec const n{normal[0], normal[1], normal[2]};
  auto const cube = pg::box({}, {1, 1, 1});
  std::vector<Support> reference(domain.numPts());
  start = Clock::now();
  for (BoxIterator it(domain); it.ok(); ++it) {
    auto& row = reference[domain.index(it())];
    pg::Vec const relative{point[0] - it()[0], point[1] - it()[1],
                           point[2] - it()[2]};
    std::vector<pg::Plane> const face{{n, pg::dot(n, relative)}};
    for (int q = 0; q < ndir; ++q) {
      auto const s =
          pg::split(cube, face, {double(cx[q]), double(cy[q]), double(cz[q])});
      if (q == 0)
        row.fluid = local(s.fluid);
      row.direct[q] = local(s.direct);
      row.hit[q] = local(s.hit[0]);
    }
  }
  double const clip_ms = elapsed(start);

  // Keep the halo inflow when auditing all interior target rows.
  std::vector<std::array<Row, ndir>> arrivals(domain.numPts());
  for (auto const& cell : eb)
    for (auto const& direction : cell.directions)
      for (auto const& route : direction.routes) {
        IntVect const target(route.target);
        if (interior.contains(target))
          arrivals[domain.index(target)][route.outgoing_direction].add(
              route.arrival);
      }

  Difference fluid, direct, hit;
  double projected = 0, clipped = 0;
  int routes = 0, weights = 0;
  for (BoxIterator it(interior); it.ok(); ++it) {
    auto const index = domain.index(it());
    auto const& cell = eb[index];
    auto const& ref = reference[index];
    fluid.observe(cell.fluid, ref.fluid);
    for (int q = 0; q < ndir; ++q) {
      Row straight, reflected;
      for (auto const& route : cell.directions[q].routes) {
        // Even returns also touched the wall. Use departure, not the
        // contact moment or impulse support, which count different sets.
        (route.reflections ? reflected : straight).add(route.departure);
        ++routes;
      }
      auto const& received = arrivals[index][q];
      CheckEbRow(received.total, cell.fluid, width, received.count);
      Row source, target;
      source.add(ref.direct[q]);
      source.add(ref.hit[q]);
      CheckEbRow(source.total, ref.fluid, width, source.count);
      auto const prev = it() - IntVect(cx[q], cy[q], cz[q]);
      target.add(reference[domain.index(prev)].direct[q]);
      target.add(ref.hit[opposite[q]]);
      CheckEbRow(target.total, ref.fluid, width, target.count);
      direct.observe(straight.total, ref.direct[q]);
      hit.observe(reflected.total, ref.hit[q]);
      weights += (ref.direct[q].volume > 0) + (ref.hit[q].volume > 0);
      if (cx[q] == sign && !cy[q] && !cz[q]) {
        projected += reflected.total.volume;
        clipped += ref.hit[q].volume;
      }
    }
  }

  // The T69 interior spans 10 x 10 in the yz projection for either normal.
  // Oblique EB2 corner quadrature is not exact plane clipping: report its
  // deviations separately from closure failures and the axial exact case.
  Print() << std::setprecision(12) << "PGRAM_E1 tilted=" << tilted
          << " sign=" << sign << " N=" << subdivisions
          << " projected_eb=" << projected << " projected_clip=" << clipped
          << " fluid_v_max=" << fluid.volume << " fluid_m_max=" << fluid.first
          << " direct_v_max=" << direct.volume
          << " direct_m_max=" << direct.first << " hit_v_max=" << hit.volume
          << " hit_m_max=" << hit.first << " hit_v_l1=" << hit.volume_sum
          << " hit_m_l1=" << hit.first_sum << " eb_routes=" << routes
          << " clip_weights=" << weights << " geometry_ms=" << geometry_ms
          << " view_ms=" << view_ms << " build_ms=" << build_ms
          << " clip_ms=" << clip_ms << '\n';
  if (!(std::abs(projected - 100) < 1.e-10 && std::abs(clipped - 100) < 1.e-10))
    throw std::runtime_error("E1 projected area mismatch");
  if (!tilted && std::max({fluid.volume, fluid.first, direct.volume,
                           direct.first, hit.volume, hit.first}) > 1.e-13)
    throw std::runtime_error("E1 axial plane support mismatch");
}
} // namespace

int main(int argc, char** argv) {
  return lbm3d::tests::RunEbTest(argc, argv, [] {
    if (amrex::ParallelDescriptor::NProcs() != 1)
      throw std::invalid_argument("E1 requires one CPU rank");
    for (bool tilted : {false, true})
      for (double sign : {1., -1.})
        for (int n : {2, 4}) {
          compare(tilted, sign, n);
          amrex::EB2::IndexSpace::pop();
        }
  });
}
