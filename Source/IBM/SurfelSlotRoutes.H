#ifndef LBM3D_IBM_SURFEL_SLOT_ROUTES_H_
#define LBM3D_IBM_SURFEL_SLOT_ROUTES_H_

#include "SurfelDirectPlan.H"

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>

#include <vector>

namespace lbm3d::ibm {

// The source-owned direct plan addresses even-step AA slots. On odd steps the
// same physical target populations live in target-owned slots. Exchange the
// static records once; only dynamic bounce masses are sent each time step.
std::vector<DirectTransportRecord>
RouteOddDirectRecords(std::vector<DirectTransportRecord> const& source_owned,
                      amrex::BoxArray const& boxes,
                      amrex::DistributionMapping const& mapping,
                      amrex::Geometry const& geometry);

} // namespace lbm3d::ibm

#endif
