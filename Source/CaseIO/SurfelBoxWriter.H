#ifndef LBM3D_SURFEL_BOX_WRITER_H_
#define LBM3D_SURFEL_BOX_WRITER_H_

#include <SurfelData.H>

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>

#include <string>
#include <vector>

namespace lbm3d {

// Write one file for every locally owned box, including empty boxes.
void WriteSurfelBoxes(std::string const& directory,
                      amrex::BoxArray const& boxes,
                      amrex::DistributionMapping const& mapping,
                      std::vector<SurfelBoxData> const& local_boxes,
                      unsigned write_threads = 1);

} // namespace lbm3d

#endif
