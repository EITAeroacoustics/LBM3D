#ifndef LBM3D_COVERED_CELL_PLAN_H_
#define LBM3D_COVERED_CELL_PLAN_H_

#include <DeviceTable.H>
#include <Distribution.H>

#include <AMReX_BoxArray.H>
#include <AMReX_BoxList.H>
#include <AMReX_GpuContainers.H>

#include <utility>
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
      if (!regions)
        return false;
      for (amrex::Long index = offsets[local_box];
           index < offsets[local_box + 1]; ++index) {
        if (regions[index].contains(i, j, k)) {
          return true;
        }
      }
      return false;
    }
  };

  // The finest level and ranks without local overlap need no mask.
  CoveredCellPlan() = default;

  CoveredCellPlan(DistributionFab const& distribution,
                  amrex::BoxArray const& covered) {
    if (covered.empty() || distribution.local_size() == 0)
      return;
    auto const& layout = distribution.boxArray();
    auto const& local_indices = distribution.IndexArray();
    std::vector<amrex::Box> regions;
    std::vector<amrex::Long> offsets(local_indices.size() + 1);
    std::vector<std::pair<int, amrex::Box>> hits;
    amrex::BoxList pieces;
    for (std::size_t local_box = 0; local_box < local_indices.size();
         ++local_box) {
      hits.clear();
      covered.intersections(layout[local_indices[local_box]], hits);
      if (hits.size() == 1) {
        regions.push_back(hits.front().second);
      } else if (!hits.empty()) {
        // Merge only exact neighbors within this parent FAB. The bounded
        // simplification pass preserves holes and avoids an exhaustive search.
        pieces.clear();
        for (auto const& hit : hits)
          pieces.push_back(hit.second);
        pieces.simplify();
        auto const& merged = pieces.data();
        regions.insert(regions.end(), merged.begin(), merged.end());
      }
      offsets[local_box + 1] = static_cast<amrex::Long>(regions.size());
    }
    if (regions.empty())
      return;
    detail::CopyToDevice(regions, m_regions);
    detail::CopyToDevice(offsets, m_offsets);
  }

  bool Empty() const noexcept { return m_regions.empty(); }

  DeviceView View() const noexcept {
    if (Empty())
      return {};
    return {m_regions.data(), m_offsets.data()};
  }

private:
  amrex::Gpu::DeviceVector<amrex::Box> m_regions;
  amrex::Gpu::DeviceVector<amrex::Long> m_offsets;
};

} // namespace lbm3d

#endif
