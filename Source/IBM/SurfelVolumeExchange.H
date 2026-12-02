#ifndef LBM3D_IBM_SURFEL_VOLUME_EXCHANGE_H_
#define LBM3D_IBM_SURFEL_VOLUME_EXCHANGE_H_

#include <SurfelPackage.H>

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>

#include <array>
#include <map>
#include <vector>

namespace lbm3d::ibm {

using SparseCellVolumes = std::map<std::array<int, 3>, double>;

// Exchange only the recorded non-full fluid cells that touch another rank's
// valid cells through a D3Q19 direction. The returned map also includes this
// rank's own records; an absent in-domain cell has full fluid volume.
SparseCellVolumes ExchangeSurfelCellVolumes(
    std::vector<SurfelBoxData> const& local_boxes, amrex::BoxArray const& boxes,
    amrex::DistributionMapping const& mapping, amrex::Geometry const& geometry);

} // namespace lbm3d::ibm

#endif
