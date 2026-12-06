#ifndef LBM3D_COVERED_CELL_PLAN_H_
#define LBM3D_COVERED_CELL_PLAN_H_

#include <Distribution.H>

#include <AMReX_BoxArray.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>

#include <vector>

namespace lbm3d {

// Keep only child-box intersections with locally owned parent FABs. A full
// integer cell mask would add one device allocation per parent grid cell.
class CoveredCellPlan {
public:
  struct DeviceView {
    amrex::Box const* regions;
    amrex::Long const* offsets;

    AMREX_GPU_DEVICE bool operator()(int local_box, int i, int j,
                                     int k) const noexcept {
      for (amrex::Long index = offsets[local_box];
           index < offsets[local_box + 1]; ++index) {
        if (regions[index].contains(i, j, k)) {
          return true;
        }
      }
      return false;
    }
  };

  CoveredCellPlan(DistributionFab const& distribution,
                  amrex::BoxArray const& covered) {
    auto const& layout = distribution.boxArray();
    auto const& local_indices = distribution.IndexArray();
    std::vector<amrex::Box> regions;
    std::vector<amrex::Long> offsets(local_indices.size() + 1);
    for (std::size_t local_box = 0; local_box < local_indices.size();
         ++local_box) {
      for (auto const& intersection :
           covered.intersections(layout[local_indices[local_box]])) {
        regions.push_back(intersection.second);
      }
      offsets[local_box + 1] = static_cast<amrex::Long>(regions.size());
    }
    m_regions.resize(regions.size());
    m_offsets.resize(offsets.size());
    if (!regions.empty()) {
      amrex::Gpu::copy(amrex::Gpu::hostToDevice, regions.begin(), regions.end(),
                       m_regions.begin());
    }
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, offsets.begin(), offsets.end(),
                     m_offsets.begin());
  }

  DeviceView View() const noexcept {
    return {m_regions.data(), m_offsets.data()};
  }

private:
  amrex::Gpu::DeviceVector<amrex::Box> m_regions;
  amrex::Gpu::DeviceVector<amrex::Long> m_offsets;
};

} // namespace lbm3d

#endif
