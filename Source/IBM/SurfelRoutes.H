#ifndef LBM3D_IBM_SURFEL_ROUTES_H_
#define LBM3D_IBM_SURFEL_ROUTES_H_

#include <SurfelPackage.H>

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>

#include <vector>

namespace lbm3d::ibm {

// Indices address the local SurfelBoxData and its direction/support records.
// Source ownership is rebuilt after every case-package rank remapping.
struct SurfelSupportRoute {
  int local_box_index;
  int direction_index;
  int support_index;
  int source_box_id;
  int source_rank;
};

std::vector<SurfelSupportRoute>
BuildSurfelRoutes(std::vector<SurfelBoxData> const& local_boxes,
                  amrex::BoxArray const& boxes,
                  amrex::DistributionMapping const& mapping);

} // namespace lbm3d::ibm

#endif
