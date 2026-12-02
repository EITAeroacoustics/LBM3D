#ifndef LBM3D_IBM_SURFEL_SLOT_ROUTES_H_
#define LBM3D_IBM_SURFEL_SLOT_ROUTES_H_

#include "SurfelDirectPlan.H"

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>

#include <vector>

namespace lbm3d::ibm {

// The source-owned direct plan addresses even-step AA slots. On odd steps the
// same physical populations live in target-owned slots. Static records and
// their value permutation are exchanged once; each step sends only FP64 values.
struct OddDirectRoutePlan {
  std::vector<DirectTransportRecord> records;
  std::vector<int> send_offsets;
  std::vector<int> send_indices;
  std::vector<int> receive_offsets;
  // Exactly one index is nonnegative for each target-owned record.
  std::vector<int> local_source_for_record;
  std::vector<int> remote_receive_for_record;
  int source_record_count = 0;
};

OddDirectRoutePlan
BuildOddDirectRoutePlan(std::vector<DirectTransportRecord> const& source_owned,
                        amrex::BoxArray const& boxes,
                        amrex::DistributionMapping const& mapping,
                        amrex::Geometry const& geometry);

std::vector<double>
RouteOddDirectPostCollision(OddDirectRoutePlan const& plan,
                            std::vector<double> const& source_post_collision);

} // namespace lbm3d::ibm

#endif
