// Use the production visibility and weight builder, with a CPU-only
// AMReX fixture. No solver state, MPI archive or GPU allocation is required.
#include "SurfelSampler.cpp"
#include <cassert>
#include <iostream>

int main(int argc, char** argv) {
  amrex::Initialize(argc, argv);
  {
    using namespace lbm3d;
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
    Obstacles obstacles;
    auto make = [&](int expected) {
      std::string error;
      SupportCost cost;
      if (expected == 1) {
        auto fixed = MakeTable(geom, boxes, box, obstacles, "fixed", error,
                               cost, SupportSearch::Standard);
        assert(!error.empty() && cost.expanded == 0 && fixed.weights.empty());
        error.clear();
      }
      auto table = MakeTable(geom, boxes, box, obstacles, "blade", error, cost,
                             SupportSearch::VisibleThreeCellRetry);
      if (expected < 0) {
        assert(error.find("insufficient visible affine support") !=
               std::string::npos);
        return table;
      }
      assert(error.empty() && cost.expanded == expected);
      assert(table.starts.size() == 2 &&
             table.starts.back() == table.offsets.size() &&
             table.offsets.size() == table.weights.size());
      auto extent = amrex::grow(domain, 3);
      std::array<double, 4> sums{};
      bool far = false;
      for (std::size_t k = 0; k < table.offsets.size(); k++) {
        auto cell = extent.atOffset(table.offsets[k]);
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
              << initial.offsets.size() << " / " << a.offsets.size() << "\n";
  }
  amrex::Finalize();
}
