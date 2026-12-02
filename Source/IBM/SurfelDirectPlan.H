#ifndef LBM3D_IBM_SURFEL_DIRECT_PLAN_H_
#define LBM3D_IBM_SURFEL_DIRECT_PLAN_H_

#include "SurfelSweptExchange.H"
#include "SurfelVolumeExchange.H"

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>

#include <array>
#include <vector>

namespace lbm3d::ibm {

// One physical target population whose ordinary AA streaming value must be
// replaced after volume transport and Surfel bounce are combined.
struct DirectTransportRecord {
  std::array<int, 3> source_cell;
  std::array<int, 3> target_cell;
  int direction;
  double source_volume;
  double target_volume;
  double swept_volume;
  double direct_volume;
};

// Source-owned records. Only cells on or next to sparse fluid-volume records,
// or with positive swept volume, enter the plan; no full-grid volume field is
// allocated. A separate step routes odd-parity records to target owners.
std::vector<DirectTransportRecord> BuildSurfelDirectPlan(
    SparseCellVolumes const& nearby_volumes, SweptVolumes const& swept_volumes,
    amrex::BoxArray const& boxes, amrex::DistributionMapping const& mapping,
    amrex::Geometry const& geometry);

} // namespace lbm3d::ibm

#endif
