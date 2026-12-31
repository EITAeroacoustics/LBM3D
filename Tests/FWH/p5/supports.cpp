// Use the production visibility and weight builder, with a CPU-only
// AMReX fixture. No solver state, MPI archive or GPU allocation is required.
#include "SurfaceSupport.cpp"
#include "SurfelSampler.cpp"
#include <SolidSurface.H>
#include <PointLayout.H>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>

// Freeze the 13ca4906 floating-point decisions independently of the search.
// Traverse the input map in x-fast order, bypassing the patch index.
namespace reference {
using namespace lbm3d::support;

bool Blocks(Triangle const& tri, Point const& p, Point const& ray) {
  auto dot = [](Point a, Point b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  };
  auto cross = [](Point a, Point b) {
    return Point{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                 a[0] * b[1] - a[1] * b[0]};
  };
  auto h = cross(ray, tri.edge2);
  double det = dot(tri.edge1, h);
  if (std::abs(det) <=
      1.e-14 * std::sqrt(dot(tri.edge1, tri.edge1) * dot(h, h)))
    return false;
  Point s{p[0] - tri.a[0], p[1] - tri.a[1], p[2] - tri.a[2]};
  constexpr double eps = 1.e-10;
  double u = dot(s, h) / det;
  if (u < -eps || u > 1 + eps)
    return false;
  auto q = cross(s, tri.edge1);
  double v = dot(ray, q) / det;
  if (v < -eps || u + v > 1 + eps)
    return false;
  double t = dot(tri.edge2, q) / det;
  return t > eps && t <= 1 + eps;
}

bool Visible(Obstacles const& cells, amrex::Box const& valid, Point p,
             Point ray, amrex::IntVect end, std::uint64_t origin) {
  if (!valid.contains(end) || cells.contains({end[0], end[1], end[2]}))
    return false;
  auto lo = end, hi = end;
  for (int d = 0; d < 3; ++d) {
    int start = int(std::floor(p[d]));
    lo[d] = std::min(start, end[d]);
    hi[d] = std::max(start, end[d]);
  }
  for (amrex::BoxIterator it(amrex::Box(lo, hi)); it.ok(); ++it) {
    auto const& iv = it();
    auto pos = cells.find({iv[0], iv[1], iv[2]});
    bool missing = !valid.contains(iv);
    if (!missing && pos == cells.end())
      continue;
    double enter = 0, exit = 1;
    for (int d = 0; d < 3; ++d) {
      if (ray[d] == 0.)
        continue;
      double a = (iv[d] - p[d]) / ray[d], b = (iv[d] + 1 - p[d]) / ray[d];
      enter = std::max(enter, std::min(a, b));
      exit = std::min(exit, std::max(a, b));
    }
    if (exit <= enter + 1.e-12)
      continue;
    if (missing || pos->second.solid || pos->second.triangles.empty())
      return false;
    for (auto const& t : pos->second.triangles)
      if (t.facet != origin && Blocks(t, p, ray))
        return false;
  }
  return true;
}

void CheckVisibility() {
  using amrex::IntVect;
  amrex::Box valid(IntVect(-2), IntVect(2));
  amrex::BoxArray boxes(valid);
  Obstacles cells;
  cells[{0, 1, 0}].solid = true;
  cells[{0, -1, 0}] = {};
  auto& triangles = cells[{0, 0, 0}].triangles;
  Point a{.5, .5, .5};
  // A disjoint fan precedes a nonplanar fan sharing edges and a vertex.
  triangles.push_back({8, {.5, .9, .9}, {0, .05, 0}, {0, 0, .05}});
  Point edges[] = {
      {0, -.25, -.25}, {0, .25, -.25}, {0, .25, .25}, {.125, -.25, .25}};
  for (int i = 0; i < 4; ++i)
    triangles.push_back({7, a, edges[i], edges[(i + 1) % 4]});
  Fan disjoint(triangles, 0, 1, IntVect(0));
  Point start{-.5, .5, .5}, ray{2., 0., 0.};
  Segment axis(start, ray, IntVect(1, 0, 0));
  assert(axis.valid && axis.Excludes(disjoint, start, ray));
  assert(!axis.Excludes(Fan(triangles, 1, 5, IntVect(0)), start, ray));
  assert(!Segment(start, {5., 0., 0.}, IntVect(1, 0, 0)).valid);
  // The segment box overlaps the fan, but the x and y slabs do not.
  Point p{-.5, .95, .91}, diagonal{2., -.45, 0.};
  Segment oblique(p, diagonal, IntVect(1, 0, 0));
  assert(oblique.Excludes(disjoint, p, diagonal));
  Point grazing{2., 1.e-13, 0.};
  assert(!Segment(p, grazing, IntVect(1, 0, 0)).Excludes(disjoint, p, grazing));
  auto compare = [&](auto const& cases) {
    ObstacleIndex index(cells, boxes);
    Patch patch(valid, lbm3d::SurfacePatchCells(valid), {{0, valid}}, index,
                true);
    cases([&](Point p, IntVect end, std::uint64_t origin = 0) {
      Point ray{end[0] + .5 - p[0], end[1] + .5 - p[1], end[2] + .5 - p[2]};
      bool expected = Visible(cells, valid, p, ray, end, origin);
      bool actual = patch.Visible(p, ray, end, origin);
      if (actual != expected) {
        std::cerr << "Visibility mismatch from " << std::hexfloat << p[0] << " "
                  << p[1] << " " << p[2] << " to " << end << " origin "
                  << origin << "\n";
        std::abort();
      }
      return actual;
    });
  };
  compare([&](auto check) {
    IntVect end(1, 0, 0);
    assert(!check({-.5, .5, .5}, end)); // Shared centre.
    assert(check({-.5, .5, .5}, end, 7));
    assert(!check({-.5, 1., 0.}, end));          // Vertex.
    assert(!check({-.5, 1. + 1.e-11, 0.}, end)); // Barycentric tolerance.
    assert(check({-.5, 1. + 1.e-8, 0.}, end));
    assert(!check({-.5, .75, .25}, end)); // Shared edge.
    assert(check(a, end));                // t=0.
    assert(check({.5 - 5.e-11, .5, .5}, end));
    assert(!check({.5 - 2.e-10, .5, .5}, end));
    assert(!check({-.5, .5, .5}, IntVect(0), 7));       // Occupied end.
    assert(!check({-.5, .5, .5}, IntVect(3, 0, 0), 7)); // Missing end.
    for (int y : {-1, 1})
      assert(!check({-.5, y + .5, .5}, IntVect(1, y, 0)));
    std::mt19937 rng(0x13ca4906);
    auto sample = [&] { return std::ldexp(double(rng()), -31) - .5; };
    for (int i = 0; i < 4096; ++i) {
      int sign = i % 2 ? 1 : -1;
      check({.5 - sign, sample(), sample()}, IntVect(sign, 0, 0));
    }
  });
  // Zero area, nearly parallel on both sides of the determinant guard,
  // and a narrow triangle hit far from the ray endpoints.
  for (double width : {0., 1.e-20}) {
    triangles = {{7, a, {0, .25, 0}, {0, 0, width}}};
    assert(!axis.Excludes(Fan(triangles, 0, 1, IntVect(0)), start, ray));
    compare([&](auto check) {
      assert(check({-.5, .5, .5}, IntVect(1, 0, 0)) == (width == 0.));
    });
  }
  for (double dy : {0., 1.e-15, 1.e-12}) {
    triangles = {{7, a, {.25, dy, 0}, {0, 0, .25}}};
    compare([&](auto check) {
      assert(check({-.5, .5, .5}, IntVect(1, 0, 0)) == (dy < 1.e-14));
    });
  }
}
} // namespace reference

void CheckSelection() {
  using namespace lbm3d;
  namespace pd = amrex::ParallelDescriptor;
  amrex::BoxArray boxes(
      amrex::Box(amrex::IntVect(0), amrex::IntVect(35, 8, 8)));
  boxes.maxSize(9);
  std::vector<SurfelBoxData> local;
  for (int i = 0; i < boxes.size(); ++i) {
    int const x = boxes[i].smallEnd(0);
    if ((x == 0 && pd::MyProc() == 0) ||
        (x == 9 && pd::MyProc() == pd::NProcs() - 1)) {
      // Repeated sources and overlapping halos must never demote a stencil.
      local.push_back({i, {}, {{}}});
      local.push_back({i, {}, {{}}});
    }
  }
  std::string error;
  auto native = support::SelectBoxes(boxes, local, true, error);
  auto runtime = support::NeededBoxes(boxes, local, true);
  static_assert(sizeof(native.needed[0]) == 1);
  assert(error.empty() && native.patches.size() == local.size() / 2);
  for (int i = 0; i < boxes.size(); ++i) {
    int const x = boxes[i].smallEnd(0);
    assert(native.needed[i] == (x < 18 ? 2 : x == 18 ? 1 : 0));
    assert(runtime.needed[i] == int(x < 27));
  }
  // A box with no facets still needs an indexable grown shell.
  amrex::BoxArray large(amrex::Box(amrex::IntVect(0), amrex::IntVect(1289)));
  auto invalid = support::SelectBoxes(large, {}, true, error);
  assert(error == "oversized surface patch box=0" && invalid.needed.empty());
}

// Compare every sender strip, including suppliers with no facets. The
// old selection marks all suppliers. Native slots only mark remote ones.
void CheckNativeRoutes() {
  using namespace lbm3d;
  namespace pd = amrex::ParallelDescriptor;
  amrex::BoxArray boxes(
      amrex::Box(amrex::IntVect(0), amrex::IntVect(35, 17, 8)));
  boxes.maxSize(9);
  amrex::Vector<int> owners(boxes.size());
  for (int i = 0; i < boxes.size(); ++i)
    owners[i] = boxes[i].smallEnd(0) < 18 ? 0 : pd::NProcs() - 1;
  amrex::DistributionMapping mapping(owners);
  amrex::LayoutData<SurfelBoxData> facets(boxes, mapping);
  for (int i : facets.IndexArray()) {
    facets[i].box_id = i;
    if (boxes[i].smallEnd(1) == 0 && boxes[i].smallEnd(0) <= 9)
      facets[i].facets.emplace_back();
  }
  auto local = grid::LocalSlots(facets);
  std::string error;
  auto old = support::SelectBoxes(boxes, local, true, error);
  auto native = support::SelectBoxes(boxes, local, true, error, &facets);
  assert(error.empty() &&
         std::count(native.needed.begin(), native.needed.end(), 1) <
             std::count(old.needed.begin(), old.needed.end(), 1));
  support::GeometryPeers a, b;
  auto reference = support::BuildGeometryRoutes(boxes, mapping, old, a);
  auto trial = support::BuildGeometryRoutes(boxes, mapping, native, b);
  assert(a.size() == b.size() && reference.size() == trial.size());
  for (auto const& [peer, packet] : a)
    assert(b.count(peer));
  for (auto const& [id, routes] : reference) {
    assert(trial.at(id).size() == routes.size());
    for (auto const& [peer, strips] : routes) {
      auto const& result = trial.at(id).at(peer);
      assert(std::is_permutation(result.begin(), result.end(), strips.begin(),
                                 strips.end()));
    }
  }
}

// Native EB tiles can arrive out of linear order. Check the exact offsets
// and normalized fractions, including a positive volume that rounds to zero.
void CheckLocalMasks() {
  using namespace lbm3d;
  using Entry = OutputMask::Entry;
  amrex::Box domain(amrex::IntVect(0), amrex::IntVect(11, 3, 3));
  amrex::Geometry geom(domain, amrex::RealBox({0., 0., 0.}, {24., 8., 8.}), 0,
                       {0, 0, 0});
  amrex::BoxArray boxes(domain);
  boxes.maxSize(4);
  amrex::LayoutData<SurfelBoxData> data(
      boxes, amrex::DistributionMapping(amrex::Vector<int>(boxes.size(), 0)));
  for (int id : data.IndexArray()) {
    auto& block = data[id];
    block.box_id = id;
    if (id == 1)
      continue;
    auto cell = [&](int offset) {
      return boxes[id].atOffset(offset).toArray();
    };
    block.fluid_cells = {
        {cell(5), .25, {}},
        {cell(2), -0., {}},
        {cell(0), std::numeric_limits<double>::denorm_min(), {}}};
  }
  auto const local = grid::LocalSlots(data);
  OutputMask stored;
  stored.AddLevel(0, geom, boxes, local);
  int visited = 0;
  auto verify = [&](int id, std::span<Entry const> entries) {
    assert(id == 2 * visited);
    ++visited;
    auto const& saved = stored.Entries(0, id);
    assert(entries.size() == 3 && entries.size() == saved.size());
    assert(entries[0].offset == 0 && entries[0].fraction == 0.);
    assert(entries[1].offset == 2 && entries[1].fraction == 0.);
    assert(entries[2].offset == 5 && entries[2].fraction == .03125);
    for (std::size_t i = 0; i < entries.size(); ++i)
      assert(entries[i].offset == saved[i].offset &&
             std::memcmp(&entries[i].fraction, &saved[i].fraction,
                         sizeof(double)) == 0);
  };
  auto const error =
      OutputMask::VisitLocalBlocks(0, geom, boxes, local, verify);
  assert(error.empty() && visited == (local.empty() ? 0 : 2));
  if (local.empty())
    return;
  // Even the last, facet-free block must report a malformed cell.
  auto check = [&](char const* expected) {
    OutputMask mask;
    auto const fail =
        OutputMask::VisitLocalBlocks(0, geom, boxes, local, [](int, auto) {});
    assert(fail == expected && fail == mask.TryAddLevel(0, geom, boxes, local));
  };
  auto& cells = data[2].fluid_cells;
  cells.push_back(cells.front());
  check("Duplicate EB2 output cell. level=0 box=2");
  cells.pop_back();
  cells.front().volume = std::numeric_limits<double>::infinity();
  check("Invalid EB2 output volume or cell. level=0 box=2");
}

// A corner reaches two blocks on the same remote rank. Send each facet
// only once, include the third layer, and exclude the fourth. The left
// owner has no geometry to return during the count handshake.
void CheckGeometryPeers() {
  using namespace lbm3d;
  namespace pd = amrex::ParallelDescriptor;
  amrex::Box domain(amrex::IntVect(0), amrex::IntVect(17, 17, 8));
  amrex::RealBox physical({0., 0., 0.}, {18., 18., 9.});
  amrex::Geometry geom(domain, physical, 0, {0, 0, 0});
  amrex::BoxArray boxes(domain);
  boxes.maxSize(9);
  amrex::Vector<int> owners(boxes.size());
  std::vector<SurfelBoxData> local;
  for (int i = 0; i < boxes.size(); ++i) {
    owners[i] = boxes[i].smallEnd(0) == 0 ? 0 : pd::NProcs() - 1;
    if (owners[i] == pd::MyProc() &&
        boxes[i].contains(amrex::IntVect(11, 8, 4))) {
      local.push_back(
          {i,
           {{{12, 8, 4}, 0., {}}},
           {{7,
             {11, 8, 4},
             {1, 0, 0},
             {{11., 8., 4.}, {11., 9., 4.}, {11., 9., 5.}, {11., 8., 5.}}}}});
    }
  }
  amrex::DistributionMapping mapping(owners);
  OutputMask mask;
  mask.AddLevel(0, geom, boxes, local);
  auto layout = support::NeededBoxes(boxes, local, true);
  std::string error;
  auto cells = support::GatherObstacles(boxes, mapping, mask, 0, local, geom,
                                        layout, error);
  assert(error.empty());
  if (pd::MyProc() == 0 || pd::MyProc() == pd::NProcs() - 1) {
    assert(cells.at({11, 8, 4}).triangles.size() == 4);
    assert(cells.count({12, 8, 4}) == size_t(pd::MyProc() == pd::NProcs() - 1));
  } else {
    assert(cells.empty());
  }

  // Only the two left boxes request native stencils. A different body on
  // the right supplies an occluder in the third layer and a solid cell in
  // the fourth. The right owner needs a count reply but no obstacle data.
  std::vector<SurfelBoxData> selected;
  for (int i = 0; i < boxes.size(); ++i)
    if (owners[i] == pd::MyProc() && boxes[i].smallEnd(0) == 0)
      selected.push_back({i, {}, {{}}});
  auto native = support::SelectBoxes(boxes, selected, true, error);
  support::GeometryPeers peers;
  support::BuildGeometryRoutes(boxes, mapping, native, peers);
  assert(peers.count(pd::MyProc()) == size_t(pd::MyProc() == 0));
  auto directed = support::GatherObstacles(boxes, mapping, mask, 0, local, geom,
                                           native, error);
  assert(error.empty());
  if (pd::MyProc() == 0) {
    assert(directed.size() == 1);
    assert(directed.at({11, 8, 4}).triangles.size() == 4);
  } else {
    assert(directed.empty());
  }

  // A bad polygon must not turn into a zero-tag mask or desynchronize
  // the remaining records. Peers with no data finish the same exchange.
  for (int count : {0, 2, 13}) {
    auto malformed = local;
    if (!malformed.empty())
      malformed.front().facets.front().vertices.resize(count);
    std::string reason;
    auto filtered = support::GatherObstacles(boxes, mapping, mask, 0, malformed,
                                             geom, layout, reason);
    assert(!filtered.count({11, 8, 4}));
    assert(reason.empty() == malformed.empty());
  }

  // Invalid geometry on just one rank disables native support everywhere.
  if (!local.empty())
    local.front().facets.front().surfel_cell[0] = -1;
  std::vector<SurfaceStencil> tables;
  bool const prepared =
      support::Precompute(geom, boxes, mapping, 0, local, tables);
  assert(!prepared);
}

// Move the same physical facet near the upper z boundary. The 32x32x64
// shell fits exactly. The deeper case actually selects offsets above 65535.
void CheckStencilWidth(int depth, lbm3d::SurfelBoxData box) {
  using namespace lbm3d;
  static_assert(!NarrowSurfaceOffsets(0) && NarrowSurfaceOffsets(1) &&
                NarrowSurfaceOffsets(65536) && !NarrowSurfaceOffsets(65537));
  amrex::Box domain(amrex::IntVect(0), amrex::IntVect(25, 25, depth - 1));
  amrex::RealBox physical({0., 0., 8. - depth}, {26., 26., 8.});
  amrex::Geometry geom(domain, physical, 0, {0, 0, 0});
  amrex::BoxArray boxes(domain);
  amrex::DistributionMapping mapping(amrex::Vector<int>{0});
  std::vector<SurfelBoxData> local;
  if (!amrex::ParallelDescriptor::MyProc()) {
    box.facets.front().surfel_cell[2] += depth - 8;
    local.push_back(box);
  }
  std::vector<SurfaceStencil> native;
  bool const ok = support::Precompute(geom, boxes, mapping, 0, local, native);
  amrex::LayoutData<SurfelBoxData> owned(boxes, mapping);
  if (!local.empty())
    owned[0] = local[0];
  auto bound = support::Precompute(geom, 0, owned);
  assert(ok && bound && &bound->facets == &owned &&
         bound->tables.size() == native.size());
  for (std::size_t i = 0; i < native.size(); ++i) {
    auto const& a = native[i];
    auto const& b = bound->tables[i];
    assert(a.starts == b.starts && a.offsets == b.offsets &&
           a.weights.size() == b.weights.size());
    if (!a.weights.empty())
      assert(!std::memcmp(a.weights.data(), b.weights.data(),
                          a.weights.size() * sizeof(double)));
  }
  OutputMask mask;
  mask.AddLevel(0, geom, boxes, local);
  auto layout = support::NeededBoxes(boxes, local, true);
  std::string error;
  auto runtime =
      support::Build(geom, boxes, mapping, mask, 0, local, "width", nullptr,
                     SupportSearch::Standard, layout, error);
  assert(ok && error.empty() && native.size() == local.size() &&
         runtime.size() == local.size());
  if (local.empty())
    return;
  auto const& a = native.front();
  auto const& b = runtime.front();
  auto const& wide = std::get<std::vector<int>>(b.offsets);
  assert(!wide.empty() && (wide.back() > 65535) == (depth == 64));
  assert(a.starts == b.starts && a.weights.size() == b.weights.size());
  assert(std::memcmp(a.weights.data(), b.weights.data(),
                     a.weights.size() * sizeof(double)) == 0);
  if (depth == 58) {
    auto const& small = std::get<std::vector<std::uint16_t>>(a.offsets);
    assert(std::equal(small.begin(), small.end(), wide.begin(), wide.end()));
  } else {
    assert(a.offsets == b.offsets);
  }
}

// The second rank owns no facets but must see the same first error and recover.
void CheckReadback(std::array<int, 6> const& counts, bool split_moments) {
  using namespace lbm3d;
  amrex::Box domain(amrex::IntVect(0), amrex::IntVect(47, 7, 7));
  amrex::Geometry geom(domain, amrex::RealBox({0., 0., 0.}, {48., 8., 8.}), 0,
                       {0, 0, 0});
  amrex::BoxArray boxes(domain);
  boxes.maxSize(8);
  amrex::DistributionMapping mapping(amrex::Vector<int>(boxes.size(), 0));
  amrex::MultiFab field(boxes, mapping, 4, 0);
  OutputMask mask;
  std::vector<SurfelBoxData> local;
  std::vector<SurfaceStencil> tables;
  if (!amrex::ParallelDescriptor::MyProc()) {
    for (int b = 5; b >= 0; --b) {
      int const n = counts[b];
      local.push_back({b, {}, {}});
      local.back().facets.resize(n);
      auto& t = tables.emplace_back();
      t.starts.resize(n + 1);
      std::iota(t.starts.begin(), t.starts.end(), std::size_t{0});
      t.weights.assign(n, 1.);
      if (b % 2)
        t.offsets.emplace<std::vector<std::uint16_t>>();
      auto shell = amrex::grow(boxes[b], surface_ghost_cells);
      std::visit(
          [&](auto& v) {
            for (int row = 0; row < n; ++row)
              v.push_back(shell.index(boxes[b].atOffset(row % 2)));
          },
          t.offsets);
    }
  }
  auto plan = MakeSurfaceSamplingPlan(
      geom, boxes, mapping, mask, 0, std::move(local), "batch", nullptr,
      SupportSearch::Standard, std::move(tables));
  MomentCost cost;
  MomentFrame frame;
  for (int step : {1, 2, 3, 4}) {
    if (step == 2)
      CacheCentroids(plan, 128);
    if (step == 4)
      CacheCentroids(plan, 1 << 20);
    auto value = [step](int b, int row, int c) {
      return 1000. * step + 100. * b + 10. * (row % 2) + c;
    };
    field.setVal(-1.);
    if (step != 3)
      for (int b : field.IndexArray())
        for (int row : {0, 1})
          for (int c = 0; c < 4; ++c)
            field[b](boxes[b].atOffset(row), c) = value(b, row, c);
    auto check = [&](std::span<double const> samples, int n) {
      if (!samples.empty() && (n == 1 || !split_moments))
        assert(samples.data() == frame.storage->host.data());
      std::size_t i = 0;
      for (auto const& box : plan.facets)
        for (int row = 0; row < int(box.facets.size()); ++row)
          for (int c = 0; c < n; ++c)
            assert(samples[i++] == value(box.box_id, row, c));
      assert(i == samples.size());
    };
    try {
      auto samples =
          SampleRegionMoments(field, step, mask, 0, plan, cost, frame);
      assert(step != 3);
      check(samples, 4);
      check(SampleFields<1>(step, *frame.storage, plan, cost), 1);
      if (step == 1) {
        // Force a density-only binding before the next four-component fill.
        FillMomentShell<1>(field, mask, 0, plan, cost, *frame.storage);
        assert(frame.storage->field.nComp() == 1);
        check(SampleFields<1>(step, *frame.storage, plan, cost), 1);
      }
    } catch (std::runtime_error const& e) {
      assert(step == 3);
      std::string message = e.what();
      assert(message.find("rank=0 batch level=0 box=5 subcell=0") !=
             std::string::npos);
      auto const x = std::to_string(boxes[5].smallEnd(0));
      assert(message.ends_with("invalid fluid support (" + x + ",0,0) step=3"));
    }
  }
}

// Only build box metadata. Rank zero owns every patch, so an undersized
// device limit must also fail on peers with no shell storage.
void CheckShellCapacity() {
  using namespace lbm3d;
  using lbm3d::detail::CheckArrayBudget;
  namespace pd = amrex::ParallelDescriptor;
  amrex::BoxArray boxes(amrex::Box(amrex::IntVect(0), amrex::IntVect(639)));
  boxes.maxSize(64);
  amrex::DistributionMapping mapping(amrex::Vector<int>(boxes.size(), 0));
  std::size_t const cells = LocalShellCells(boxes, mapping);
  assert(cells == (pd::MyProc() ? 0u : 1000u * 70 * 70 * 70));
  // CPU-only AMReX has no dedicated device or pinned-memory ceiling.
  assert(lbm3d::detail::DeviceByteLimit() == address_limit);
  assert(MomentHeadroom() == address_limit &&
         lbm3d::detail::PinnedByteLimit() == address_limit);
  // Synthetic capacities only. Never allocate at the address limit.
  struct SyntheticArray {
    std::size_t count;
    std::size_t capacity() const { return count; }
    double const* data() const { return nullptr; }
  };
  auto const huge = SyntheticArray{address_limit / sizeof(double)};
  assert(CapacityBytes(huge, SyntheticArray{1}) > address_limit);
  assert(CapacityBytes(SyntheticArray{address_limit}) > address_limit);
  assert(SampleStorage::VectorBytes(0, 8) == 0);
  assert(SampleStorage::VectorBytes(address_limit, 8) > address_limit);
  assert((SampleStorage{address_limit, 1}.HostBytes() > address_limit));
  // CPU device and pinned vectors occupy the same host address space.
  auto const physical = SampleStorage{11, 3, 7}.Physical();
  assert(physical.host == 21 && !physical.pinned && !physical.device);
  assert(detail::FitsArrayBudget({address_limit - 2, 1, 1}, address_limit));
  CheckShell(cells, sizeof(int), 1372000000ULL, "binding");
  CheckShell(cells, moment_bytes, 10976000000ULL, "field");
  auto reject = [](std::size_t count, std::size_t limit) {
    try {
      CheckShell(count, moment_bytes, limit, "test");
      assert(false);
    } catch (std::runtime_error const& e) {
      assert(std::string(e.what()).find("rank=0 test shell exceeds capacity") !=
             std::string::npos);
    }
  };
  reject(cells, 10976000000ULL - 1);
  reject(pd::MyProc() ? 0 : address_limit / moment_bytes + 1, address_limit);
  // No payload allocated. Two valid independent frames do not fit a
  // one-frame device budget. A shared frame and column buffer do.
  SurfaceSamplingPlan plan;
  plan.local_shell_cells = cells;
  surface::SurfaceStorage shared;
  surface::SurfaceStorage joint(surface::SurfaceStorage::Ownership::PerRegion);
  std::vector<surface::QuadSurface> geometry(2);
  geometry[0].panels = geometry[1].panels = pd::NProcs();
  for (auto* storage : {&shared, &joint}) {
    storage->IncludeFrame(plan);
    storage->IncludeFrame(plan);
    storage->transfer = 96;
    assert(storage->Total(geometry).host == 96 + surface::panel_bytes + 48);
  }
  // Each local surface has one panel. Its six connectivity entries
  // overlap the dynamic columns, but never a second geometry column.
  assert(surface::SurfaceRows::GeometryBytes(geometry) == 48);
  geometry.front().nodes = 4 * pd::NProcs();
  assert(surface::SurfaceRows::GeometryBytes(geometry) == 96);
  auto polygon = std::make_shared<surface::PolygonRows>();
  polygon->points.resize(12);
  polygon->connectivity.resize(14);
  geometry.back().polygons = polygon;
  assert(surface::SurfaceRows::GeometryBytes(geometry) == 288);
  shared.shared.binding_scratch = 300;
  assert(shared.Total(geometry).host ==
         96 + surface::panel_bytes + 300 +
             CapacityBytes(polygon->points, polygon->connectivity));
  auto const once = shared.Total(geometry);
  auto const both = joint.Total(geometry);
  assert(once.device == cells * moment_bytes && both.device == 2 * once.device);
  CheckArrayBudget(once, false, nullptr, 10976000000ULL, 0);
  CheckArrayBudget(both, false, nullptr, 21952000000ULL, 0);
  auto reject_combined = [](SampleStorage const& bytes, std::size_t pinned,
                            std::size_t device) {
    try {
      CheckArrayBudget(bytes, false, nullptr, device, pinned);
      assert(false);
    } catch (std::runtime_error const& e) {
      assert(std::string(e.what()).find("sampling capacity exceeded rank=0") !=
             std::string::npos);
    }
  };
  reject_combined(both, 0, 21952000000ULL - 1);
  reject_combined({pd::MyProc() ? 0 : address_limit - 1, 1, 1}, 1, 1);
  reject_combined({0, 0, pd::MyProc() ? 0 : address_limit + 1}, 0,
                  std::numeric_limits<std::size_t>::max());
  if (pd::NProcs() > 1) {
    // Only rank 1 fails. Every peer must receive its counts and phase.
    auto const local =
        pd::MyProc() == 1 ? ArrayCapacity{11, 3, 7} : ArrayCapacity{};
    try {
      CheckArrayBudget(local, false, "layout", 6, 3);
      assert(false);
    } catch (std::runtime_error const& e) {
      assert(std::string(e.what()) ==
             "combined capacity exceeded phase=layout rank=1 host_bytes=14 "
             "pinned_bytes=3 pinned_limit=3 device_bytes=7 device_limit=6");
    }
  }
  // Complementary peaks, metadata only. The first wall has the longest
  // weights and pageable readback. The second grows the batch, row starts
  // and pinned readback. Both index widths stay live in the shared frame.
  SurfaceSamplingPlan wide, narrow;
  if (!pd::MyProc()) {
    wide.local_shell_cells = 2000;
    wide.local_facets = 1200;
    wide.largest_block = 800;
    wide.staging = {801, 16000, 0};
    narrow.local_shell_cells = 3000;
    narrow.local_facets = narrow.largest_block = 1600;
    narrow.staging = {1601, 0, 9600};
  }
  surface::SurfaceStorage mixed;
  mixed.IncludeFrame(wide);
  mixed.IncludeFrame(narrow);
  auto const peaks = mixed.Total({});
  constexpr auto expected = 3000 * moment_bytes + 1601 * sizeof(std::size_t) +
                            16000 * sizeof(int) + 9600 * sizeof(std::uint16_t) +
                            (16000 + 6400) * sizeof(double);
  assert(peaks.host == (pd::MyProc() ? 0 : 4800 * sizeof(double)));
  assert(peaks.pinned == (pd::MyProc() ? 0 : 6400 * sizeof(double)));
  assert(peaks.device == (pd::MyProc() ? 0 : expected));
  CheckArrayBudget(peaks, false, nullptr, expected, 6400 * sizeof(double));
  reject_combined(peaks, 6400 * sizeof(double), expected - 1);
  SampleStorage drains;
  drains.Peak({32, 8, 0});
  drains.Peak({16, 32, 0});
  assert(drains.host == 32 && drains.pinned == 32);
  if (pd::MyProc())
    drains = {};
  CheckArrayBudget(drains, false, nullptr, 0, 32);
  reject_combined(drains, 31, 0);
  drains.Add({pd::MyProc() ? 0 : address_limit});
  reject_combined(drains, 32, 0);
  plan.local_shell_cells = pd::MyProc() ? 0 : address_limit / moment_bytes + 1;
  SurfaceSamplingPlan::FrameSize overflow;
  overflow.Include(plan, false);
  reject_combined(overflow.Total(), 0, address_limit);
  MomentFrame frame;
  frame.PlanStorage(cells, false, true);
  assert(!frame.storage->checked_first_frame);
  frame.PlanStorage(cells, true, true);
  assert(!frame.storage->checked_first_frame);
}

// Adding the low wall changes the high wall's local patch slot. Source
// slots also differ from shell slots because the middle boxes are omitted.
void CheckSharedGrid() {
  using namespace lbm3d;
  namespace pd = amrex::ParallelDescriptor;
  amrex::Box domain(amrex::IntVect(0), amrex::IntVect(63, 7, 7));
  amrex::Geometry geom(domain, amrex::RealBox({0., 0., 0.}, {64., 8., 8.}), 0,
                       {0, 0, 0});
  amrex::BoxArray boxes(domain);
  boxes.maxSize(8);
  amrex::Vector<int> owners;
  for (int i = 0; i < boxes.size(); ++i)
    owners.push_back(i % pd::NProcs());
  amrex::DistributionMapping mapping(owners);
  amrex::MultiFab field(boxes, mapping, 4, 0);
  OutputMask mask;
  auto make = [&](int id) {
    std::vector<SurfelBoxData> local;
    std::vector<SurfaceStencil> tables;
    if (mapping[id] == pd::MyProc()) {
      local.push_back({id, {}, {{}}});
      auto& table = tables.emplace_back();
      table.starts = {0, 1};
      auto const box = boxes[id];
      auto const grown = amrex::grow(box, surface_ghost_cells);
      table.offsets = std::vector<int>{int(grown.index(box.smallEnd()))};
      table.weights = {1.};
    }
    return MakeSurfaceSamplingPlan(geom, boxes, mapping, mask, 0,
                                   std::move(local), "wall", nullptr,
                                   SupportSearch::Standard, std::move(tables));
  };
  auto high = make(6), low = make(1);
  // The first of these two excluded cells is a required AA support.
  // A caller lending a full moment field must exclude both.
  {
    std::vector<SurfelBoxData> local;
    bool const owns = pd::MyProc() == mapping[6];
    if (owns)
      local.push_back({6,
                       {{boxes[6].atOffset(0).toArray(), 0., {}},
                        {boxes[6].atOffset(3).toArray(), 0., {}}},
                       {}});
    OutputMask excluded;
    excluded.AddLevel(0, geom, boxes, local);
    SurfaceSamplingPlan::FrameSize direct, aa;
    direct.Include(high, true, &excluded);
    aa.Include(high, false, &excluded);
    auto const shell_bytes = high.local_shell_cells * moment_bytes;
    auto const bytes = owns ? sizeof(amrex::Long) : 0;
    assert(direct.binding_scratch == 2 * bytes);
    assert(aa.binding_scratch == bytes);
    assert(direct.field_bytes == shell_bytes + 2 * bytes);
    assert(aa.field_bytes ==
           shell_bytes + bytes + high.grid->cells.size() * sizeof(int));
    auto pending = aa.Total();
    pending.Add({aa.binding_scratch});
    MomentFrame::CheckAvailable(pending);
    // Bind both layouts against the same source, including ranks without
    // local patches. A change of source kind must replace the device map.
    auto const& grid = *high.grid;
    amrex::MultiFab shell(grid.patches, grid.mapping, 4, density_ghost_cells);
    auto bind = [&](bool full) {
      return BindShell(field, shell, grid, excluded, 0, full);
    };
    auto binding = bind(true);
    assert(binding == bind(true) && binding->cells.empty());
    assert(CapacityBytes(binding->excluded) == direct.binding_scratch);
    binding = bind(false);
    assert(binding == bind(false) &&
           binding->cells.size() == grid.cells.size());
    assert(CapacityBytes(binding->excluded) == aa.binding_scratch);
    binding = bind(true);
    assert(binding->cells.empty() &&
           CapacityBytes(binding->excluded) == direct.binding_scratch);
  }
  MomentFrame frame;
  MomentCost cost;
  auto check = [&](SurfaceSamplingPlan const& plan, int id, int step) {
    field.setVal(-1.);
    for (int b : field.IndexArray())
      for (int c = 0; c < 4; ++c)
        field[b](field[b].box().smallEnd(), c) = 10. * step + b;
    auto values = SampleRegionMoments(field, step, mask, 0, plan, cost, frame);
    assert(frame.storage->checked_first_frame);
    assert(frame.HasSource(true) && !frame.HasSource(false));
    SurfaceSamplingPlan::FrameSize shared;
    shared.Include(plan, true, &mask);
    assert(shared.binding_host == 0 && shared.binding_scratch == 0);
    assert(LocalFabBytes(frame.storage->field) ==
           plan.local_shell_cells * moment_bytes);
    assert(values.size() == (mapping[id] == pd::MyProc() ? 4u : 0u));
    for (double v : values)
      assert(v == 10. * step + id);
    if (!values.empty()) {
      auto const& shell =
          frame.storage->field.atLocalIdx(plan.local_patches.front());
      auto const neighbor = boxes[id + 1];
      for (int c = 0; c < 4; ++c) {
        assert(std::isnan(shell(shell.box().smallEnd(), c)));
        assert(shell(neighbor.smallEnd(), c) == 10. * step + id + 1);
      }
    }
  };
  check(high, 6, 1);
  ShareMomentGrid({&high, &low}, boxes, mapping);
  assert(high.local_shell_cells == low.local_shell_cells);
  check(high, 6, 2);
  check(low, 1, 2);
  check(high, 6, 3);
  // Fill the two missing blocks, then reuse that full selection in a union.
  auto middle = make(4);
  ShareMomentGrid({&low, &middle, &high}, boxes, mapping);
  assert(high.grid->patches.size() == boxes.size());
  assert(high.grid->selected_to_original.empty());
  check(middle, 4, 4);
  assert(frame.storage->binding->local_sources.empty());
  auto extra = make(1);
  ShareMomentGrid({&high, &extra}, boxes, mapping);
  assert(high.grid->patches.size() == boxes.size());
  check(high, 6, 5);
  check(extra, 1, 5);
  assert(frame.ReleaseShell());
  assert(frame.ReleaseShell()); // A rejected switch may be retried.
  assert(!frame.HasSource(true) && !frame.HasSource(false));
  check(high, 6, 6);
}

void CheckSliceCounts() {
  using lbm3d::OutputMask;
  amrex::Box valid(amrex::IntVect(0), amrex::IntVect(3, 1, 0));
  amrex::Box slice(amrex::IntVect(1, 0, 0), amrex::IntVect(2, 1, 0));
  std::vector<OutputMask::Entry> entries{{1, 0.}, {2, .5}, {3, 0.}, {6, 0.}};
  std::array<std::uint8_t, 4> kinds;
  std::array<double, 4> fractions;
  assert(OutputMask::FillSlice(entries, valid, slice, kinds, fractions) == 2);
  assert((kinds == std::array<std::uint8_t, 4>{1, 2, 3, 1}));
  assert((fractions == std::array<double, 4>{0., .5, 1., 0.}));
  assert(OutputMask::FillSlice(entries, valid, slice, kinds, {}) == 2);
  assert((kinds == std::array<std::uint8_t, 4>{1, 3, 3, 1}));
}

void CheckSamplingTransfers() {
  using namespace lbm3d;
  namespace pd = amrex::ParallelDescriptor;
  assert(PointBuffers::Steps(PointBuffers::max_supports, 4) == 1);
  assert(PointBuffers::Steps(65536, 4) == 4);
  assert(PointBuffers::Elements(PointBuffers::max_supports, 1, 4) *
             sizeof(amrex::Real) ==
         (16u << 20));
  assert(PointBuffers::Elements(0, 1, 4) == 0);

  // Only exchange counts for this over-INT_MAX wire layout.
  auto const rank = pd::MyProc();
  int const other = pd::NProcs() - 1;
  std::vector<amrex::Long> sizes(pd::NProcs());
  constexpr amrex::Long words = 50LL * 42949673;
  static_assert(words > INT_MAX);
  if (!rank) {
    sizes.front() = words;
    if (other)
      sizes.back() = 4;
  } else if (rank == other) {
    sizes.front() = 8;
  }
  surface::wall::Exchange geometry(std::move(sizes));
  if (!rank) {
    assert(geometry.recv.front() == words);
    if (other) {
      assert(geometry.from.back() == words && geometry.to.back() == words);
      assert(geometry.recv.back() == 8);
    }
  } else {
    assert(geometry.recv.front() == (rank == other ? 4 : 0));
  }
  if (!other)
    return;

  // Send two full chunks plus one panel. Empty ranks still take the tag.
  PeerExchange plan;
  constexpr int width = PeerChunks<double>::Width;
  constexpr int count = 2 * width + 4;
  std::vector<double> storage;
  if (rank == 0 || rank == other) {
    storage.assign(count + 8, -1.);
    if (rank == 0) {
      plan.sends.push_back({other, 4, count});
      std::iota(storage.begin() + 4, storage.end() - 4, 0.);
    } else {
      plan.receives.push_back({0, 4, count});
    }
  }
  surface::ReserveSurfaceExchange(plan);
  assert(plan.sends.size() == (rank == 0 ? 3 : 0));
  assert(plan.receives.size() == (rank == other ? 3 : 0));
  auto const tag = plan.Begin(storage.data());
  plan.Send(storage.data(), tag);
  plan.WaitReceives();
  plan.WaitSends();
  if (rank == other) {
    assert(storage[3] == -1. && storage[count + 4] == -1.);
    for (int i = 0; i < count; ++i)
      assert(storage[i + 4] == i);
  }
}

int main(int argc, char** argv) {
  amrex::Initialize(argc, argv);
  reference::CheckVisibility();
  CheckSelection();
  CheckNativeRoutes();
  CheckLocalMasks();
  CheckGeometryPeers();
  CheckReadback({1, 2, 1025, 0, 5, 6}, true);   // Three batches then one.
  CheckReadback({0, 0, 0, 0, 512, 512}, false); // Exactly 4096 values.
  CheckReadback({0, 0, 0, 0, 0, 1025}, false);  // One oversized box.
  CheckShellCapacity();
  CheckSamplingTransfers();
  CheckSharedGrid();
  CheckSliceCounts();
  {
    using namespace lbm3d;
    using namespace lbm3d::support;
    amrex::Box domain(amrex::IntVect(0), amrex::IntVect(8));
    amrex::RealBox physical({0., 0., 0.}, {9., 9., 9.});
    amrex::Geometry geom(domain, physical, 0, {0, 0, 0});
    amrex::BoxArray boxes(domain);
    SurfelBoxData box{
        0,
        {},
        {{1,
          {4, 4, 4},
          {1, 0, 0},
          {{4.75, 4., 4.}, {4.75, 5., 4.}, {4.75, 5., 5.}, {4.75, 4., 5.}}}}};
    CheckStencilWidth(58, box);
    CheckStencilWidth(64, box);
    auto masked = box;
    masked.fluid_cells = {{{6, 5, 60}, .5, {}}, {{6, 4, 60}, 0., {}}};
    CheckStencilWidth(64, masked);
    // One local box on rank zero. With two ranks the sole archive row
    // belongs to rank one, so both empty send and empty receive are tested.
    amrex::DistributionMapping mapping(amrex::Vector<int>{0});
    amrex::MultiFab field(boxes, mapping, 4, 0);
    OutputMask mask;
    std::vector<SurfelBoxData> local;
    if (!amrex::ParallelDescriptor::MyProc())
      local.push_back(box);
    if (!local.empty())
      local.front().fluid_cells.push_back({{6, 4, 4}, 0., {}});
    mask.AddLevel(0, geom, boxes, local);
    surface::SolidSurface wall("solid", 0, local);
    auto archive = wall.Describe("body", domain);
    wall.Prepare(geom, boxes, mapping, mask, "body", local);
    if (amrex::ParallelDescriptor::MyProc() ==
        amrex::ParallelDescriptor::NProcs() - 1) {
      auto const& facet = box.facets.front();
      assert(archive.polygons->points == facet.vertices);
      auto const panel = archive.panel(0);
      assert(panel.row == 0 && panel.area == 1.);
      assert(panel.center == FacetCentroid(facet));
      assert(panel.normal == facet.normal);
      assert(panel.vertices == surface::Panel{}.vertices);
      assert(panel.nodes == surface::Panel{}.nodes);
    } else {
      assert(archive.polygons->points.empty());
    }
    surface::WallTransfer transfer;
    MomentCost moments;
    MomentFrame frame;
    // A larger block that misses the budget must not prevent a later
    // narrow block from fitting. A repeated request must not upload twice.
    {
      SurfaceSamplingPlan partial;
      partial.tables.resize(3);
      auto& wide = partial.tables[0];
      auto& small = partial.tables[1];
      wide.starts = small.starts = {0, 4};
      wide.offsets = std::vector<int>{0, 1, 2, 65536};
      small.offsets = std::vector<std::uint16_t>{0, 1, 2, 65535};
      wide.weights = small.weights = {0.25, 0.25, 0.25, 0.25};
      auto bytes = 2 * sizeof(std::size_t) +
                   4 * (sizeof(double) + sizeof(std::uint16_t));
      CentroidBudget protected_frame;
      protected_frame.ProtectFrame(SampleStorage::limit);
      assert(protected_frame.Cache(partial) == 0);
      assert(CacheCentroids(partial, bytes - 1) == 0);
      assert(CacheCentroids(partial, bytes) == bytes);
      assert(!wide.resident && wide.weights.size() == 4);
      assert(small.resident && small.weights.empty() && small.starts.empty());
      assert(!partial.tables.back().resident);
      assert(CacheCentroids(partial, bytes) == 0);
    }
    assert(wall.Cache(0) == 0);
    for (int step : {1, 2, 3, 4}) {
      if (step == 3) {
        auto bytes = wall.Cache(1 << 20);
        assert((bytes > 0) == !local.empty());
      }
      for (int c = 0; c < 4; ++c)
        field.setVal(1. + (step + c) / 128., c, 1);
      if (!local.empty())
        field[0](amrex::IntVect(6, 4, 4), 0) = -1.;
      auto before = transfer.scratch.data();
      auto view =
          wall.Sample(field, step, mask, frame, moments, transfer, nullptr, 0.);
      if (!local.empty())
        assert(std::isnan(frame.storage->field[0](amrex::IntVect(6, 4, 4), 0)));
      auto const ranks = amrex::ParallelDescriptor::NProcs();
      assert(view.count ==
             size_t(amrex::ParallelDescriptor::MyProc() == ranks - 1));
      if (view.count) {
        for (int c = 0; c < 4; ++c)
          assert(std::abs(view.data[0][c] - (1. + (step + c) / 128.)) < 1.e-12);
        assert(std::abs(view.data[0][4] - step / 384.) < 1.e-12);
      }
      assert(ranks > 1 || transfer.scratch.empty());
      assert(step == 1 || before == transfer.scratch.data());
    }
    auto layout = NeededBoxes(boxes, {box}, true);
    Obstacles obstacles;
    auto make = [&](int expected) {
      std::string error;
      ObstacleIndex const index(obstacles, boxes);
      SupportCost cost;
      if (expected == 1) {
        auto fixed = MakeTable(geom, boxes, box, index, layout, "fixed", error,
                               cost, SupportSearch::Standard);
        assert(!error.empty() && cost.expanded == 0 && fixed.weights.empty());
        error.clear();
      }
      auto table = MakeTable(geom, boxes, box, index, layout, "blade", error,
                             cost, SupportSearch::VisibleThreeCellRetry);
      if (expected < 0) {
        assert(error.find("insufficient visible affine support") !=
               std::string::npos);
        return table;
      }
      assert(error.empty() && cost.expanded == expected);
      auto const& offsets = std::get<std::vector<int>>(table.offsets);
      assert(table.starts.size() == 2 &&
             table.starts.back() == offsets.size() &&
             offsets.size() == table.weights.size());
      auto extent = amrex::grow(domain, 3);
      std::array<double, 4> sums{};
      bool far = false;
      for (std::size_t k = 0; k < offsets.size(); k++) {
        auto cell = extent.atOffset(offsets[k]);
        auto w = table.weights[k];
        if (expected) {
          assert(cell[0] >= 6);
          assert(cell[1] != 4 || cell[2] != 4);
          far |= cell[0] == 7;
        }
        sums[0] += w;
        for (int j = 0; j < 3; j++)
          sums[1 + j] += w * (cell[j] + .5 - (j ? 4.5 : 4.75));
      }
      assert(far == bool(expected));
      sums[0] -= 1;
      for (double v : sums)
        assert(std::abs(v) < 1e-12);
      return table;
    };
    auto initial = make(0);
    // A thin patch through the centre ray. Mark all x=5 cells as cut;
    // the unblocked x=6 plane alone cannot support a 3-D affine fit.
    for (int j = 0; j < 9; ++j)
      for (int k = 0; k < 9; ++k) {
        auto& cell = obstacles[{5, j, k}];
        double y = j == 4 && k == 4 ? 4.3 : j + .01;
        double z = j == 4 && k == 4 ? 4.3 : k + .01;
        double span = j == 4 && k == 4 ? .5 : .01;
        cell.triangles.push_back({2, {5.5, y, z}, {0, span, 0}, {0, 0, span}});
      }
    auto a = make(1), b = make(1);
    assert(a.starts == b.starts && a.offsets == b.offsets &&
           a.weights == b.weights);
    for (auto& cell : obstacles)
      cell.second.solid = true;
    make(-1);
    std::cout << "PASS thin screen, affine expansion and blocked fit, supports "
              << initial.weights.size() << " / " << a.weights.size() << "\n";
  }
  amrex::Finalize();
}
