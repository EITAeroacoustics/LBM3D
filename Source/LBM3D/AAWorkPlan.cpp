#include "LBM3D.H"
#include "AAWorkPlan.H"
#include "HaloExchange.H"

#include <AMReX_Gpu.H>

#include <limits>
#include <vector>

using namespace amrex;

namespace lbm3d {

namespace {

void AppendAACellGroups(std::vector<detail::AACellGroup>& groups,
                        Box const& box, int local_box) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      box.numPts() <= std::numeric_limits<int>::max(),
      "An AA grid region exceeds the supported cell-index range.");
  int const cell_count = static_cast<int>(box.numPts());
  for (Long first_cell = 0; first_cell < cell_count;
       first_cell += detail::aa_group_size) {
    groups.push_back({local_box, static_cast<int>(first_cell), cell_count,
                      box.smallEnd(0), box.smallEnd(1), box.smallEnd(2),
                      box.length(0), box.length(1)});
  }
}

void UploadAACellGroups(std::vector<detail::AACellGroup> const& host,
                        Gpu::DeviceVector<detail::AACellGroup>& device) {
  device.resize(host.size());
  if (!host.empty()) {
    Gpu::copy(Gpu::hostToDevice, host.begin(), host.end(), device.begin());
  }
}

} // namespace

void LBM3D::BuildAACellGroups() {
  std::vector<detail::AACellGroup> groups;
  auto const& boxes = m_distribution.boxArray();
  auto const& local_indices = m_distribution.IndexArray();
  for (int local_box = 0; local_box < static_cast<int>(local_indices.size());
       ++local_box) {
    AppendAACellGroups(groups, boxes[local_indices[local_box]], local_box);
  }
  UploadAACellGroups(groups, m_aa_plan->all_cells);
  m_aa_plan->all_cells_built = true;
}

void LBM3D::BuildAARegionGroups(int interior_stream_count) {
  auto const& local_indices = m_distribution.IndexArray();
  for (int parity = 0; parity < 2; ++parity) {
    auto const& dependencies = m_halo_exchange->Dependencies(parity == 0);
    std::vector<detail::AACellGroup> remote;
    std::vector<std::vector<detail::AACellGroup>> after(interior_stream_count);
    for (int local_box = 0; local_box < static_cast<int>(local_indices.size());
         ++local_box) {
      int const global_box = local_indices[local_box];
      auto const& regions = dependencies[local_box];
      for (Box const& box : regions.remote_send_producers) {
        AppendAACellGroups(remote, box, local_box);
      }
      auto& stream_groups = after[global_box % interior_stream_count];
      for (Box const& box : regions.after_remote_cells) {
        AppendAACellGroups(stream_groups, box, local_box);
      }
    }
    UploadAACellGroups(remote, m_aa_plan->remote_groups[parity]);
    auto& device_after = m_aa_plan->after_groups[parity];
    device_after.resize(interior_stream_count);
    for (int stream = 0; stream < interior_stream_count; ++stream) {
      UploadAACellGroups(after[stream], device_after[stream]);
    }
  }
  m_aa_plan->region_groups_built = true;
}

} // namespace lbm3d
