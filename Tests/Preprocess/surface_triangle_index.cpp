#include <SurfaceTriangleIndex.H>
#include <SurfelGeneration.H>

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_Geometry.H>

#include <array>
#include <cassert>
#include <stdexcept>
#include <vector>

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    using namespace lbm3d::preprocess;
    amrex::Box const domain(amrex::IntVect(0, 0, 0), amrex::IntVect(3, 1, 1));
    amrex::RealBox const bounds({0.0, 0.0, 0.0}, {4.0, 2.0, 2.0});
    amrex::Array<int, 3> const periodic{0, 0, 0};
    amrex::Geometry const geometry(domain, bounds, 0, periodic);
    amrex::BoxArray boxes(domain);
    boxes.maxSize(2);
    assert(boxes.size() == 2);

    std::vector<SurfaceTriangle> const triangles{
        {10, Triangle{{Point3{1.0, 0.2, 0.2}, Point3{1.0, 1.6, 0.2},
                       Point3{1.0, 0.2, 1.6}}}},
        {11, Triangle{{Point3{2.0, 0.2, 0.2}, Point3{2.0, 1.6, 0.2},
                       Point3{2.0, 0.2, 1.6}}}},
        {12, Triangle{{Point3{1.5, 0.2, 0.2}, Point3{2.5, 1.6, 0.2},
                       Point3{2.5, 0.2, 1.6}}}}};
    SurfaceTriangleIndex const index(triangles, boxes, geometry, {0, 1});
    assert(index.ForBox(0).size() == 2);
    assert(index.ForBox(1).size() == 2);
    assert(index.ForBox(0)[0]->id == 10 && index.ForBox(0)[1]->id == 12);
    assert(index.ForBox(1)[0]->id == 11 && index.ForBox(1)[1]->id == 12);
    SurfaceTriangleIndex const sparse(triangles, boxes, geometry, {1});
    assert(sparse.ForBox(1).size() == 2);
    bool missing_box_rejected = false;
    try {
      static_cast<void>(sparse.ForBox(0));
    } catch (std::out_of_range const&) {
      missing_box_rejected = true;
    }
    assert(missing_box_rejected);
    for (int box_id = 0; box_id < boxes.size(); ++box_id) {
      auto const& box = boxes[box_id];
      CellRegion const region{
          {box.smallEnd(0), box.smallEnd(1), box.smallEnd(2)},
          {box.bigEnd(0), box.bigEnd(1), box.bigEnd(2)},
          {0.0, 0.0, 0.0},
          {1.0, 1.0, 1.0}};
      auto const reference = BuildLocalSurfels(triangles, region);
      auto const selected = BuildLocalSurfels(index.ForBox(box_id), region);
      assert(reference.size() == selected.size());
      for (std::size_t position = 0; position < reference.size(); ++position) {
        assert(reference[position].triangle_id ==
               selected[position].triangle_id);
        assert(reference[position].cell == selected[position].cell);
        assert(reference[position].geometry.area ==
               selected[position].geometry.area);
        assert(reference[position].geometry.centroid ==
               selected[position].geometry.centroid);
      }
    }
  }
  amrex::Finalize();
}
