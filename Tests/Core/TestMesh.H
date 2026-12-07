#ifndef LBM3D_TEST_MESH_H_
#define LBM3D_TEST_MESH_H_

#include <AMReX_AmrMesh.H>
#include <AMReX_ParmParse.H>

#include <GridLayout.H>

#include <array>

struct TestMesh {
  amrex::Geometry geometry;
  lbm3d::GridLayout layout;
};

class TestBaseGrid : private amrex::AmrMesh {
public:
  TestBaseGrid(amrex::Geometry const& geometry, amrex::AmrInfo const& info)
      : amrex::AmrMesh(geometry, info) {}

  lbm3d::GridLayout Build() {
    MakeNewGrids(0.0);
    return m_layout;
  }

private:
  void
  MakeNewLevelFromScratch(int, amrex::Real, amrex::BoxArray const& boxes,
                          amrex::DistributionMapping const& mapping) override {
    m_layout = {boxes, mapping};
  }

  lbm3d::GridLayout m_layout;
};

inline TestMesh ReadTestMesh() {
  amrex::ParmParse amr_pp("amr");
  amrex::Vector<int> cells;
  amr_pp.getarr("n_cell", cells);
  int blocking_factor;
  int max_grid_size;
  amr_pp.get("blocking_factor", blocking_factor);
  amr_pp.get("max_grid_size", max_grid_size);
  amrex::ParmParse geom_pp("geometry");
  amrex::Vector<amrex::Real> lo_values, hi_values;
  amrex::Vector<int> periodic_values;
  geom_pp.getarr("prob_lo", lo_values);
  geom_pp.getarr("prob_hi", hi_values);
  geom_pp.getarr("is_periodic", periodic_values);
  std::array<amrex::Real, 3> lo{lo_values[0], lo_values[1], lo_values[2]};
  std::array<amrex::Real, 3> hi{hi_values[0], hi_values[1], hi_values[2]};
  amrex::Array<int, 3> periodic{periodic_values[0], periodic_values[1],
                                periodic_values[2]};
  amrex::Box domain(amrex::IntVect(0),
                    amrex::IntVect(cells[0] - 1, cells[1] - 1, cells[2] - 1));
  amrex::RealBox bounds(lo, hi);
  amrex::Geometry geometry(domain, bounds, 0, periodic);
  amrex::AmrInfo info;
  info.blocking_factor = {amrex::IntVect(blocking_factor)};
  info.max_grid_size = {amrex::IntVect(max_grid_size)};
  return {geometry, TestBaseGrid(geometry, info).Build()};
}

#endif
