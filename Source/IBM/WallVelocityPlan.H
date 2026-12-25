#ifndef LBM3D_IBM_WALL_VELOCITY_PLAN_H_
#define LBM3D_IBM_WALL_VELOCITY_PLAN_H_

#include "ReflectedExchange.H"
#include <Distribution.H>
#include <EbTransportData.H>
#include <SurfelData.H>

namespace lbm3d {
class PhysicalPopulationReader;
}

namespace lbm3d::ibm::detail {

// Samples the completed AA state, before any wall collision or streaming.
// Every rank participates even if it only supplies a neighbor's samples.
class WallVelocityPlan {
public:
  using Cell = case_io::CellIndex;
  struct Read {
    Cell cell;
    int grid, slot;
  };

  void Define(std::vector<Cell> const& requests, amrex::BoxArray const& boxes,
              amrex::DistributionMapping const& mapping);
  std::vector<Read> const& LocalReads() const { return local; }
  void Bind(DistributionFab const& field);
  double const* Gather(PhysicalPopulationReader const& reader);
  void AddStorage(ReflectedStorage& bytes) const;
  std::size_t RemoteCells() const { return unpack.size() / 3; }

private:
  DistributionFab const* state = nullptr;
  std::vector<Read> local;
  lbm3d::detail::BoundaryPlan<Read> reads;
  lbm3d::detail::BoundaryPlan<int> pack, unpack;
  lbm3d::detail::ExchangeStaging<double> staging;
  ReflectedExchange exchange;
  amrex::Gpu::DeviceVector<double> velocity;
};

} // namespace lbm3d::ibm::detail
#endif
