#include "DistributedRecords.H"
#include "EbTransport.H"
#include "EbWallGuardBuilder.H"
#include "EbWallResponse.H"
#include "TestCheck.H"

#include <AMReX_BoxIterator.H>
#include <AMReX_EB2.H>
#include <AMReX_EB2_IF_Box.H>
#include <AMReX_EB2_IF_Cylinder.H>
#include <iomanip>
#include <AMReX_EB2_IF_Plane.H>
#include <AMReX_EB2_IF_Sphere.H>
#include <AMReX_EB2_IF_Union.H>
#include <AMReX_MultiCutFab.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>

namespace {
using namespace amrex;
using namespace lbm3d::preprocess;
using namespace lbm3d::d3q19;
using lbm3d::case_io::CellIndex;
using lbm3d::case_io::Point3;
using lbm3d::case_io::TransportMoment;
constexpr int size = 12;
constexpr Point3 width{1., 1., 1.};

struct Transfer {
  CellIndex source;
  int incoming;
  EbRoute route;
};

struct Row {
  TransportMoment total;
  int count = 0;
};

void CheckReverse(EbTransportCell const& target, Transfer const& path) {
  auto const& route = path.route;
  auto const& reverse =
      target.directions[opposite[route.outgoing_direction]].routes;
  auto found =
      std::find_if(reverse.begin(), reverse.end(), [&](auto const& other) {
        return other.target == path.source &&
               other.outgoing_direction == opposite[path.incoming] &&
               other.reflections == route.reflections;
      });
  LBM_TEST_CHECK(found != reverse.end());
  CheckEbRow(found->arrival, route.departure, width, 1);
  CheckEbRow(found->departure, route.arrival, width, 1);
}

void CheckDirection(EbTransportCell const& cell, int q) {
  auto const& direction = cell.directions[q];
  IntVect const velocity(cx[q], cy[q], cz[q]);
  TransportMoment impulse;
  // Positive affine post-collision population, integrated in source
  // coordinates.
  auto mass = [](TransportMoment const& m) {
    auto const& first = m.first_moment;
    return m.volume + 0.25 * first[0] - 0.5 * first[1] + 0.125 * first[2];
  };
  double total = 0;
  for (auto const& route : direction.routes) {
    LBM_TEST_CHECK(mass(route.departure) > 0);
    total += mass(route.departure);
    if (route.reflections == 0) {
      LBM_TEST_CHECK(route.first_contact.volume == 0.);
      continue;
    }
    double const volume = route.departure.volume;
    LBM_TEST_CHECK(route.first_contact.volume == volume);
    if (route.reflections % 2) {
      impulse.volume += volume;
    }
    for (int d = 0; d < 3; ++d) {
      auto const first = route.departure.first_moment[d];
      if (route.reflections % 2) {
        impulse.first_moment[d] += first;
      }
      int const axis = (d + 1) % 3;
      auto offset = [&](int i) {
        return route.first_contact.first_moment[i] -
               route.departure.first_moment[i];
      };
      // Impulse about any origin must have the same lever arm on this ray.
      LBM_TEST_CHECK(std::abs(offset(d) * velocity[axis] -
                              offset(axis) * velocity[d]) <= 2.e-13 * volume);
      if (route.reflections == 1) {
        double const arrived = route.arrival.first_moment[d] +
                               (route.target[d] - cell.source[d]) * volume;
        double const expected = 2 * route.first_contact.first_moment[d] -
                                first - velocity[d] * volume;
        LBM_TEST_CHECK(std::abs(arrived - expected) <= 2.e-13 * volume);
      }
    }
  }
  CheckEbRow(impulse, direction.impulse_support, width,
             static_cast<int>(direction.routes.size()));
  LBM_TEST_CHECK(std::abs(total - mass(cell.fluid)) <=
                 2.e-13 * cell.fluid.volume);
}

void CheckPlane(EbTransportCell const& cell, double wall) {
  double const fraction = std::clamp(wall - cell.source[0], 0., 1.);
  CheckEbRow(
      cell.fluid,
      {fraction, {0.5 * fraction * fraction, 0.5 * fraction, 0.5 * fraction}},
      width, 1);
  for (int q = 0; q < ndir; ++q) {
    auto const& direction = cell.directions[q];
    double const direct =
        cx[q] == 1 ? std::clamp(wall - cell.source[0] - 1, 0., 1.) : fraction;
    auto const& hit = direction.impulse_support;
    if (std::abs(hit.volume - (fraction - direct)) > 1.e-13) {
      amrex::AllPrint() << "plane " << cell.source[0] << " q=" << q
                        << " hit=" << hit.volume
                        << " expected=" << fraction - direct << "\n";
      LBM_TEST_CHECK(false);
    }
    LBM_TEST_CHECK(std::abs(hit.first_moment[0] -
                            0.5 * (fraction * fraction - direct * direct)) <
                   1.e-13);
    LBM_TEST_CHECK(std::abs(direction.impulse_second[4] - 0.25 * hit.volume) <
                   1.e-13);
    LBM_TEST_CHECK(std::abs(hit.first_moment[1] - 0.5 * hit.volume) < 1.e-13);
    LBM_TEST_CHECK(std::abs(hit.first_moment[2] - 0.5 * hit.volume) < 1.e-13);
    for (auto const& route : direction.routes) {
      LBM_TEST_CHECK(route.reflections <= 1);
    }
  }
}

std::uint64_t HashRoute(Transfer const& path) {
  std::uint64_t value = 14695981039346656037ULL;
  auto append = [&](double scalar) {
    std::uint64_t bits;
    std::memcpy(&bits, &scalar, sizeof(bits));
    value = (value ^ bits) * 1099511628211ULL;
  };
  for (int d = 0; d < 3; ++d) {
    append(path.source[d]);
    append(path.route.target[d]);
    append(path.route.departure.first_moment[d]);
    append(path.route.arrival.first_moment[d]);
    append(path.route.first_contact.first_moment[d]);
  }
  append(path.incoming);
  append(path.route.outgoing_direction);
  append(path.route.reflections);
  append(path.route.departure.volume);
  return value;
}

// Two cut cells in a single transport cell. Check the moments received
// by each side independently, including reversal and a two-hit prefix.
void CheckSmallContacts() {
  using namespace lbm3d::case_io;
  Box const box(IntVect(0), IntVect(3));
  BaseFab<EBCellFlag> flags(box, 1);
  FArrayBox area(box, 1);
  IntVect const here(1, 1, 1), left(0, 1, 1), right(2, 1, 1), upper(1, 2, 1);
  auto run = [&](double first, double other, int hits, bool response,
                 bool diagonal, bool reverse) {
    for (BoxIterator it(box); it.ok(); ++it)
      flags(it(), 0).setRegular();
    auto const a = diagonal ? upper : here;
    flags(a, 0).setSingleValued();
    area(a, 0) = first;
    if (other > 0.) {
      flags(right, 0).setSingleValued();
      area(right, 0) = other;
    }
    if (hits == 2) {
      flags(left, 0).setSingleValued();
      area(left, 0) = 1.;
    }
    EbWallGuardBuilder builder(response, area.const_array(), 4);
    builder.Record(diagonal ? 7 : (reverse ? 2 : 1), reverse ? right : here,
                   IntVect(0), {.25, .5, .75}, .125, hits, {},
                   flags.const_array());
    EbTransportCell cell{};
    cell.fluid.volume = 1.;
    WallSpin spin{};
    builder.Finish(cell, width, spin);
    LBM_TEST_CHECK(cell.guards.size() == 1);
    auto const& codes = cell.guards.front().contacts;
    LBM_TEST_CHECK(codes.size() == (other > 0 || hits == 2 ? 2 : 1));
    if (hits == 2) {
      LBM_TEST_CHECK(codes.front() > 0 && codes.back() < 0 &&
                     spin.returns.size() == 4);
      for (auto const& pair : spin.returns)
        LBM_TEST_CHECK(pair.volume == .03125);
    } else {
      LBM_TEST_CHECK(spin.returns.empty());
      for (int code : codes)
        LBM_TEST_CHECK(code < 0 && -code < EbWallGuard::radix);
    }
    double total = 0., assigned = 0.;
    for (auto const& dep : spin.deposits) {
      LBM_TEST_CHECK(dep.volume > 0.);
      for (int d = 0; d < 3; ++d)
        LBM_TEST_CHECK(dep.offset[d] == dep.volume * (d + 1) * .25);
      total += dep.volume;
      if (hits == 2)
        LBM_TEST_CHECK(dep.volume == .0625);
      if (dep.code > 0 && IntVect(WallFacetOffset(dep.code)) == a)
        assigned = dep.volume;
    }
    LBM_TEST_CHECK(total == .125 * hits);
    return assigned;
  };
  // EB2 area is measured in subcell units, h^2 comprises 16 such units.
  double const tiny = 0x1p-26, cap = (ndir - 1) * 0x1p-22;
  double const expected = .125 * tiny / (tiny + cap);
  LBM_TEST_CHECK(run(tiny, 1., 1, true, false, false) == expected);
  LBM_TEST_CHECK(run(tiny, 1., 1, true, false, true) == expected);
  LBM_TEST_CHECK(run(tiny, 1., 1, true, true, false) == expected);
  LBM_TEST_CHECK(run(tiny, 0., 1, true, false, false) == .125);
  LBM_TEST_CHECK(run(cap, 1., 1, true, false, false) == .0625);
  LBM_TEST_CHECK(run(tiny, .25, 1, true, false, false) == expected);
  LBM_TEST_CHECK(run(tiny, 3. * tiny, 1, true, false, false) == .03125);
  LBM_TEST_CHECK(run(tiny, 1., 1, false, false, false) == .0625);
  LBM_TEST_CHECK(run(tiny, 1., 2, true, false, false) == .0625);
  LBM_TEST_CHECK(run(0x1p-80, 1., 1, true, false, false) > 0.);
}

void CheckWallResponse() {
  using namespace lbm3d::preprocess::wall_response;
  CellIndex const root{4, 5, 6};
  // Incident +x directions have dependent mass and normal constraints.
  // A unit y or z residual is shared by the opposite diagonal pair.
  std::map<int, double> const volumes{
      {1, 1.}, {7, 1.}, {9, 1.}, {11, 1.}, {13, 1.}};
  auto const row = Project(root, {1., 0., 0.}, volumes);
  LBM_TEST_CHECK(row.columns.size() == 5);
  for (auto const& col : row.columns) {
    LBM_TEST_CHECK(std::abs(col.projection[0]) < 1.e-13);
    LBM_TEST_CHECK(std::abs(col.projection[1] + 0.5 * cy[col.q]) < 1.e-13);
    LBM_TEST_CHECK(std::abs(col.projection[2] + 0.5 * cz[col.q]) < 1.e-13);
  }
  auto rejects = [&](auto run) {
    try {
      run();
    } catch (std::runtime_error const& error) {
      return std::string(error.what()).find("(4,5,6)") != std::string::npos;
    }
    return false;
  };
  LBM_TEST_CHECK(rejects([&] { Project(root, {0., 1., 0.}, volumes); }));
  LBM_TEST_CHECK(rejects([&] { Invert(root, {1., 2., 2., 4.}, 2); }));
  LBM_TEST_CHECK(rejects([&] { Invert(root, {1., 0., 0., 1.e-10}, 2); }));
  auto const inverse = Invert(root, {0., 2., 1., 0.}, 2);
  LBM_TEST_CHECK(inverse[1] == 1. && inverse[2] == 0.5);
  // A return to the same facet still has a nonidentity response.
  Group group;
  group.normals[root] = {1., 0., 0.};
  group.volumes[root] = volumes;
  group.pairs[{{root, 7}, {root, 9}}] = 0.25;
  auto const coupled = group.Build(root);
  LBM_TEST_CHECK(coupled.inverse.size() == 9);
  LBM_TEST_CHECK(std::abs(coupled.inverse[4] - 4. / 3.) < 1.e-13);
}

void CheckRejection() {
  TransportMoment const fluid{0.5, {0.125, 0.25, 0.25}};
  auto rejected = [&](TransportMoment const& input) {
    try {
      CheckEbRow(input, fluid, width, 1);
    } catch (std::invalid_argument const&) {
      return true;
    }
    return false;
  };
  auto invalid = fluid;
  invalid.first_moment[0] += 1.e-9;
  LBM_TEST_CHECK(rejected(invalid));
  invalid = fluid;
  invalid.volume -= 1.e-9;
  LBM_TEST_CHECK(rejected(invalid));
}

void Run(std::string const& shape, int subdivisions, int block, double wall) {
  int const levels = subdivisions == 1   ? 0
                     : subdivisions == 2 ? 1
                     : subdivisions == 4 ? 2
                                         : 3;
  LBM_TEST_CHECK((1 << levels) == subdivisions && block > 0);
  Box const domain(IntVect(0), IntVect(size - 1));
  Box const interior = amrex::grow(domain, -1);
  RealBox const physical({0., 0., 0.}, {size, size, size});
  Geometry const coarse(domain, physical, 0, {0, 0, 0});
  Geometry const fine(amrex::refine(domain, subdivisions), physical, 0,
                      {0, 0, 0});
  BoxArray boxes(domain);
  boxes.maxSize(block);
  DistributionMapping const mapping(boxes);
  auto fine_boxes = boxes;
  fine_boxes.refine(subdivisions);
  auto build = [&](auto const& implicit) {
    EB2::Build(EB2::makeShop(implicit), fine, levels, levels);
  };
  double shift = 0., radius = 3.17;
  ParmParse("test").query("shift", shift);
  ParmParse("test").query("radius", radius);
  RealArray center{6.1 + shift, 6.2, 5.95};
  if (shape == "cylinder") {
    build(EB2::CylinderIF(radius, 2, center, false));
    center[2] = 6.;
  } else if (shape == "plane") {
    build(EB2::PlaneIF({wall, 0., 0.}, {1., 0., 0.}));
  } else if (shape == "oblique") {
    build(EB2::PlaneIF({wall, 6., 6.}, {1., 0.5, -0.25}));
  } else if (shape == "sphere") {
    build(EB2::SphereIF(radius, center, false));
  } else if (shape == "stl") {
    EB2::Build(fine, levels, levels);
  } else if (shape == "corner") {
    build(EB2::makeUnion(
        EB2::BoxIF({3.21, 3.21, 3.21}, {8.71, 5.71, 8.71}, false),
        EB2::BoxIF({3.21, 3.21, 3.21}, {5.71, 8.71, 8.71}, false)));
  } else {
    throw std::invalid_argument("Unknown EB2 fixture");
  }
  auto factory = makeEBFabFactory(fine, fine_boxes, mapping,
                                  {subdivisions, subdivisions, subdivisions},
                                  EBSupport::full);
  auto reference =
      makeEBFabFactory(coarse, boxes, mapping, {1, 1, 1}, EBSupport::full);
  // Integrate the solid complement and the EB surface independently of routes.
  double measures[6]{};
  double h = 1. / subdivisions;
  for (MFIter tile(factory->getVolFrac()); tile.isValid(); ++tile) {
    for (BoxIterator it(tile.validbox()); it.ok(); ++it) {
      auto const& iv = it();
      double alpha = factory->getVolFrac()[tile](iv, 0);
      if (alpha == 1.)
        continue;
      measures[0] += (1. - alpha) * h * h * h;
      for (int d = 0; d < 3; ++d) {
        double delta = alpha > 0 ? factory->getCentroid()[tile](iv, d) : 0.;
        measures[1 + d] +=
            ((1. - alpha) * (iv[d] + .5) - alpha * delta) * h * h * h * h;
      }
      if (alpha == 0.)
        continue;
      double area = factory->getBndryArea()[tile](iv, 0) * h * h;
      measures[4] += area;
      if (shape == "sphere" || shape == "cylinder") {
        double dot = 0., norm = 0.;
        for (int d = 0; d < (shape == "sphere" ? 3 : 2); ++d) {
          double v = center[d] -
                     (iv[d] + .5 + factory->getBndryCent()[tile](iv, d)) * h;
          dot += v * factory->getBndryNormal()[tile](iv, d);
          norm += v * v;
        }
        measures[5] += area * std::abs(1. - dot / std::sqrt(norm));
      }
    }
  }
  ParallelDescriptor::ReduceRealSum(measures, 6);
  if (shape == "sphere" || shape == "cylinder") {
    double pi = std::acos(-1.);
    double volume =
        pi * radius * radius * (shape == "sphere" ? 4. * radius / 3. : size);
    double area = 2 * pi * radius * (shape == "sphere" ? 2 * radius : size);
    double error = 0.;
    for (int d = 0; d < 3; ++d)
      error =
          std::max(error, std::abs(measures[d + 1] / measures[0] - center[d]));
    Print() << std::setprecision(12)
            << "EB_METRIC volume=" << std::abs(measures[0] / volume - 1)
            << " area=" << std::abs(measures[4] / area - 1)
            << " centroid=" << error << " normal=" << measures[5] / measures[4]
            << "\n";
    LBM_TEST_CHECK(std::abs(measures[0] / volume - 1) < .2 * h * h &&
                   std::abs(measures[4] / area - 1) < .2 * h * h &&
                   error < .25 * h && measures[5] / measures[4] < .1 * h);
  }
  std::map<CellIndex, EbTransportCell> owned;
  std::map<std::pair<CellIndex, int>, Row> rows;
  std::vector<std::vector<char>> outgoing(ParallelDescriptor::NProcs());
  std::uint64_t digest = 0;
  Long reflected = 0, multiple = 0;
  double multi_volume = 0., hit_volume = 0., projected = 0., wall_moment = 0.;
  std::array<double, 6> load{};
  for (MFIter tile(factory->getVolFrac()); tile.isValid(); ++tile) {
    EbTransportView const view(*factory, tile, subdivisions);
    for (BoxIterator it(boxes[tile.index()]); it.ok(); ++it) {
      auto cell = view.Build(it());
      double const volume = reference->getVolFrac()[tile](it(), 0);
      TransportMoment expected{volume, {}};
      for (int d = 0; d < 3; ++d) {
        double const delta = volume > 0 && volume < 1
                                 ? reference->getCentroid()[tile](it(), d)
                                 : 0.;
        expected.first_moment[d] = volume * (0.5 + delta);
      }
      CheckEbRow(cell.fluid, expected, width, 1);
      if (shape == "plane" && interior.contains(it())) {
        CheckPlane(cell, wall);
      }
      for (int q = 0; q < ndir; ++q) {
        CheckDirection(cell, q);
        for (auto const& route : cell.directions[q].routes) {
          LBM_TEST_CHECK(route.departure.volume > 0 &&
                         route.arrival.volume == route.departure.volume);
          LBM_TEST_CHECK(route.outgoing_direction ==
                         (route.reflections % 2 ? opposite[q] : q));
          IntVect const target(route.target);
          if (route.reflections == 0) {
            LBM_TEST_CHECK(target == it() + IntVect(cx[q], cy[q], cz[q]));
            CheckEbRow(route.departure, route.arrival, width, 1);
          }
          if (!interior.contains(target)) {
            continue;
          }
          reflected += route.reflections > 0;
          if (route.reflections > 1) {
            multi_volume += route.departure.volume;
          }
          if (route.reflections > 0) {
            hit_volume += route.departure.volume;
          }
          if (route.reflections % 2 && q == 1) {
            projected += route.departure.volume;
            wall_moment += cell.source[0] * route.first_contact.volume +
                           route.first_contact.first_moment[0];
          }
          if (route.reflections % 2) {
            double const scale = 2. * weight_numerators[q] / weight_denominator;
            IntVect const velocity(cx[q], cy[q], cz[q]);
            auto radius = [&](int d) {
              return (cell.source[d] - size / 2) * route.first_contact.volume +
                     route.first_contact.first_moment[d];
            };
            for (int d = 0; d < 3; ++d) {
              int const a = (d + 1) % 3, b = (d + 2) % 3;
              load[d] += scale * route.departure.volume * velocity[d];
              load[3 + d] +=
                  scale * (radius(a) * velocity[b] - radius(b) * velocity[a]);
            }
          }
          multiple += route.reflections > 1;
          auto const owners = boxes.intersections(Box(target, target));
          LBM_TEST_CHECK(owners.size() == 1);
          Transfer const path{cell.source, q, route};
          digest += HashRoute(path);
          AppendRecord(outgoing[mapping[owners.front().first]], path);
        }
      }
      owned.emplace(cell.source, std::move(cell));
    }
  }

  auto const incoming = ExchangeByteChunks(std::move(outgoing));
  std::size_t cursor = 0;
  while (cursor < incoming.bytes.size()) {
    auto const path =
        ReadRecord<Transfer>(incoming.bytes, cursor, incoming.bytes.size());
    auto const& route = path.route;
    CheckReverse(owned.at(route.target), path);
    auto& row = rows[{route.target, route.outgoing_direction}];
    ++row.count;
    row.total.volume += route.arrival.volume;
    for (int d = 0; d < 3; ++d) {
      row.total.first_moment[d] += route.arrival.first_moment[d];
    }
  }
  for (auto const& [key, cell] : owned) {
    if (interior.contains(IntVect(key))) {
      for (int q = 0; q < ndir; ++q) {
        auto const& row = rows[{key, q}];
        CheckEbRow(row.total, cell.fluid, width, row.count);
      }
    }
  }
  ParallelDescriptor::ReduceLongSum(reflected);
  ParallelDescriptor::ReduceLongSum(multiple);
  ParallelDescriptor::ReduceRealSum(multi_volume);
  ParallelDescriptor::ReduceRealSum(hit_volume);
  ParallelDescriptor::ReduceRealSum(projected);
  ParallelDescriptor::ReduceRealSum(wall_moment);
  ParallelDescriptor::ReduceRealSum(load.data(), 6);
  if (shape == "plane") {
    LBM_TEST_CHECK(std::abs(projected - 100.) < 1.e-10);
    LBM_TEST_CHECK(std::abs(load[0] - 100. / 3.) < 1.e-10);
    LBM_TEST_CHECK(std::abs(wall_moment / projected - wall) < 1.e-12);
  }
  if (shape == "oblique") {
    LBM_TEST_CHECK(std::abs(projected - 100.) < 1.e-10);
  }
  if (shape == "sphere" || shape == "corner") {
    for (double value : load) {
      LBM_TEST_CHECK(std::abs(value) < 1.e-11);
    }
  }
  if (shape == "sphere" || shape == "oblique" || shape == "plane") {
    LBM_TEST_CHECK(multiple == 0);
  }
  if (shape == "corner" && subdivisions > 1) {
    LBM_TEST_CHECK(multi_volume > 0.);
  }
  LBM_TEST_CHECK(reflected > 0);
  MPI_Allreduce(MPI_IN_PLACE, &digest, 1, MPI_UINT64_T, MPI_SUM,
                ParallelDescriptor::Communicator());
  Print() << "EB2 shape=" << shape << " subdivisions=" << subdivisions
          << " reflected=" << reflected << " multiple=" << multiple
          << " multi_volume=" << multi_volume << " hit_volume=" << hit_volume
          << " projected=" << projected << " net_x=" << load[0]
          << " fingerprint=" << digest << "\n";
}

} // namespace

int main(int argc, char** argv) {
  amrex::Initialize(argc, argv);
  try {
    int subdivisions = 2, block = 5;
    double wall = 6.25;
    std::string shape = "plane";
    amrex::ParmParse params("test");
    params.query("shape", shape);
    params.query("subdivisions", subdivisions);
    params.query("block", block);
    params.query("wall", wall);
    CheckRejection();
    CheckSmallContacts();
    CheckWallResponse();
    Run(shape, subdivisions, block, wall);
    amrex::EB2::IndexSpace::pop();
  } catch (std::exception const& error) {
    amrex::Abort(error.what());
  }
  amrex::Finalize();
}
