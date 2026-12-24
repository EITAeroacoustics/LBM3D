// Use the production visibility and weight builder, with a CPU-only
// AMReX fixture. No solver state, MPI archive or GPU allocation is required.
#include "SurfaceSupport.cpp"
#include "SurfelSampler.cpp"
#include <SolidSurface.H>
#include <array>
#include <cassert>
#include <iostream>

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
  assert(a.starts == b.starts && a.weights == b.weights);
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
  MomentFrame frame;
  MomentCost cost;
  auto check = [&](SurfaceSamplingPlan const& plan, int id, int step) {
    field.setVal(-1.);
    for (int b : field.IndexArray())
      for (int c = 0; c < 4; ++c)
        field[b](field[b].box().smallEnd(), c) = 10. * step + b;
    auto values = SampleRegionMoments(field, step, mask, 0, plan, cost, frame);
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
  check(high, 6, 2);
  check(low, 1, 2);
  check(high, 6, 3);
}

int main(int argc, char** argv) {
  amrex::Initialize(argc, argv);
  CheckSelection();
  CheckGeometryPeers();
  CheckReadback({1, 2, 1025, 0, 5, 6}, true);   // Three batches then one.
  CheckReadback({0, 0, 0, 0, 512, 512}, false); // Exactly 4096 values.
  CheckReadback({0, 0, 0, 0, 0, 1025}, false);  // One oversized box.
  CheckSharedGrid();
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
