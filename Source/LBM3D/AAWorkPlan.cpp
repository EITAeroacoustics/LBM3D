#include "LBM3D.H"
#include "AAWorkPlan.H"
#include "HaloExchange.H"

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_BoxList.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>

#include <limits>
#include <vector>

using namespace amrex;

namespace lbm3d {

namespace {

void AppendAACellGroups(std::vector<detail::AACellGroup>& groups,
                        Box const& box, int local_box, int strength_box = -1) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      box.numPts() <= std::numeric_limits<int>::max(),
      "An AA grid region exceeds the supported cell-index range.");
  int const cell_count = static_cast<int>(box.numPts());
  for (Long first_cell = 0; first_cell < cell_count;
       first_cell += detail::aa_group_size) {
    groups.push_back({local_box, static_cast<int>(first_cell), cell_count,
                      box.smallEnd(0), box.smallEnd(1), box.smallEnd(2),
                      box.length(0), box.length(1), strength_box});
  }
}

std::vector<std::vector<detail::LocalSpongePatch>>
LocalSpongePatches(DistributionFab const& distribution,
                   MultiFab const* strength) {
  std::vector<std::vector<detail::LocalSpongePatch>> patches(
      distribution.local_size());
  if (strength == nullptr) {
    return patches;
  }
  auto const& boxes = distribution.boxArray();
  auto const& mapping = distribution.DistributionMap();
  for (MFIter mfi(*strength, false); mfi.isValid(); ++mfi) {
    Box const& cells = mfi.validbox();
    auto const parents = boxes.intersections(cells);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        parents.size() == 1 && boxes[parents.front().first].contains(cells) &&
            mapping[parents.front().first] ==
                strength->DistributionMap()[mfi.index()],
        "Sparse sponge patch must belong to one local distribution box.");
    // GPU array handles use each MultiFab's local index, not the global box
    // index. Keep both indices in the group after confirming the same owner.
    int const local_box = distribution.localindex(parents.front().first);
    patches[local_box].push_back({cells, strength->localindex(mfi.index())});
  }
  return patches;
}

void AppendSplitGroups(std::vector<detail::AACellGroup>& regular,
                       std::vector<detail::AACellGroup>& absorbed,
                       Box const& cells, int local_box,
                       std::vector<detail::LocalSpongePatch> const& patches) {
  BoxList affected;
  for (auto const& patch : patches) {
    Box const overlap = cells & patch.cells;
    if (overlap.ok()) {
      affected.push_back(overlap);
      AppendAACellGroups(absorbed, overlap, local_box, patch.strength_box);
    }
  }
  for (Box const& normal : amrex::complementIn(cells, affected)) {
    AppendAACellGroups(regular, normal, local_box);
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

void LBM3D::BuildSpongePatchPlan() {
  m_aa_plan->sponge_patches =
      LocalSpongePatches(m_distribution, m_sponge_strength.get());
  if (!m_has_body_force || !m_sponge_strength) {
    return;
  }
  std::vector<int> offsets{0};
  std::vector<SpongeForcePatch> force_patches;
  for (auto const& local_patches : m_aa_plan->sponge_patches) {
    for (auto const& patch : local_patches) {
      Box const& box = patch.cells;
      force_patches.push_back({box.smallEnd(0), box.smallEnd(1),
                               box.smallEnd(2), box.bigEnd(0), box.bigEnd(1),
                               box.bigEnd(2), patch.strength_box});
    }
    offsets.push_back(static_cast<int>(force_patches.size()));
  }
  auto& plan = *m_aa_plan;
  plan.force_mask_offsets.resize(offsets.size());
  plan.force_mask_patches.resize(force_patches.size());
  Gpu::copy(Gpu::hostToDevice, offsets.begin(), offsets.end(),
            plan.force_mask_offsets.begin());
  if (!force_patches.empty()) {
    Gpu::copy(Gpu::hostToDevice, force_patches.begin(), force_patches.end(),
              plan.force_mask_patches.begin());
  }
}

void LBM3D::BuildAACellGroups() {
  std::vector<detail::AACellGroup> groups;
  std::vector<detail::AACellGroup> absorbed;
  auto const& boxes = m_distribution.boxArray();
  auto const& local_indices = m_distribution.IndexArray();
  auto const& patches = m_aa_plan->sponge_patches;
  for (int local_box = 0; local_box < static_cast<int>(local_indices.size());
       ++local_box) {
    AppendSplitGroups(groups, absorbed, boxes[local_indices[local_box]],
                      local_box, patches[local_box]);
  }
  UploadAACellGroups(groups, m_aa_plan->all_cells.regular);
  UploadAACellGroups(absorbed, m_aa_plan->all_cells.absorbed);
  m_aa_plan->all_cells_built = true;
}

void LBM3D::BuildAARegionGroups(int interior_stream_count) {
  auto const& local_indices = m_distribution.IndexArray();
  auto const& patches = m_aa_plan->sponge_patches;
  for (int parity = 0; parity < 2; ++parity) {
    auto const& dependencies = m_halo_exchange->Dependencies(parity == 0);
    auto& interior = m_aa_plan->interior[parity];
    interior.resize(interior_stream_count);
    std::vector<detail::AACellGroup> remote;
    std::vector<detail::AACellGroup> remote_absorbed;
    std::vector<std::vector<detail::AACellGroup>> after(interior_stream_count);
    std::vector<std::vector<detail::AACellGroup>> after_absorbed(
        interior_stream_count);
    for (int local_box = 0; local_box < static_cast<int>(local_indices.size());
         ++local_box) {
      int const global_box = local_indices[local_box];
      auto const& regions = dependencies[local_box];
      for (Box const& box : regions.remote_send_producers) {
        AppendSplitGroups(remote, remote_absorbed, box, local_box,
                          patches[local_box]);
      }
      int const stream = global_box % interior_stream_count;
      for (Box const& box : regions.after_remote_cells) {
        // Large regular regions amortize one kernel launch. Keep thin
        // fragments and boxes with sponge patches in the grouped kernels.
        constexpr int min_box_groups = 512;
        if (patches[local_box].empty() &&
            box.numPts() >= min_box_groups * detail::aa_group_size) {
          interior[stream].regular_boxes.push_back({global_box, box});
        } else {
          AppendSplitGroups(after[stream], after_absorbed[stream], box,
                            local_box, patches[local_box]);
        }
      }
    }
    UploadAACellGroups(remote, m_aa_plan->remote[parity].regular);
    UploadAACellGroups(remote_absorbed, m_aa_plan->remote[parity].absorbed);
    for (int stream = 0; stream < interior_stream_count; ++stream) {
      UploadAACellGroups(after[stream], interior[stream].regular);
      UploadAACellGroups(after_absorbed[stream], interior[stream].absorbed);
    }
  }
  m_aa_plan->region_groups_built = true;
}

} // namespace lbm3d
