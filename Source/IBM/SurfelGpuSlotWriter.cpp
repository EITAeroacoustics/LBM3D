#include "SurfelGpuSlotWriter.H"

#include <D3Q19.H>

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>

namespace lbm3d::ibm {

SurfelGpuSlotWriter::SurfelGpuSlotWriter(
    SurfelSlotPlan const& plan, amrex::BoxArray const& boxes,
    amrex::DistributionMapping const& mapping) {
  std::map<int, std::vector<SlotJob>> by_box;
  int const rank = amrex::ParallelDescriptor::MyProc();
  for (int index = 0; index < plan.entries.size(); ++index) {
    auto const& entry = plan.entries[index];
    auto const& slot = entry.address;
    amrex::IntVect const cell(
        AMREX_D_DECL(slot.slot_cell[0], slot.slot_cell[1], slot.slot_cell[2]));
    auto const intersections = boxes.intersections(amrex::Box(cell, cell));
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        intersections.size() == 1 &&
            mapping[intersections.front().first] == rank,
        "Surfel AA slot must belong to the local rank.");
    double const weight = double(d3q19::weight_numerators[slot.direction]) /
                          double(d3q19::weight_denominator);
    by_box[intersections.front().first].push_back(
        {slot.slot_cell, slot.slot_component, entry.direct_index,
         plan.bounce_offsets[index], plan.bounce_offsets[index + 1],
         entry.direct_volume, entry.target_volume, weight});
  }
  std::vector<SlotJob> ordered;
  ordered.reserve(plan.entries.size());
  for (auto const& [box, jobs] : by_box) {
    m_batches.emplace(box, BoxBatch{static_cast<int>(ordered.size()),
                                    static_cast<int>(jobs.size())});
    ordered.insert(ordered.end(), jobs.begin(), jobs.end());
  }
  m_jobs.resize(ordered.size());
  m_direct_values.resize(plan.entries.size());
  m_bounce_masses.resize(plan.bounce_offsets.back());
  m_host_bounce_masses.resize(plan.bounce_offsets.back());
  if (!ordered.empty()) {
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, ordered.begin(), ordered.end(),
                     m_jobs.begin());
  }
}

void SurfelGpuSlotWriter::Prepare(std::vector<double> const& post_collision,
                                  std::vector<BounceSlotMass> const& bounce) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      post_collision.size() == m_direct_values.size(),
      "Surfel direct value count differs from the GPU slot plan.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      bounce.size() == m_bounce_masses.size(),
      "Surfel bounce mass count differs from the GPU slot plan.");
  if (!post_collision.empty()) {
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, post_collision.begin(),
                     post_collision.end(), m_direct_values.begin());
  }
  for (int index = 0; index < bounce.size(); ++index) {
    m_host_bounce_masses[index] = bounce[index].mass;
  }
  if (!bounce.empty()) {
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, m_host_bounce_masses.begin(),
                     m_host_bounce_masses.end(), m_bounce_masses.begin());
  }
  amrex::Gpu::streamSynchronizeAll();
}

void SurfelGpuSlotWriter::Apply(DistributionFab& state) const {
  auto const* jobs = m_jobs.data();
  auto const* direct = m_direct_values.data();
  auto const* bounce = m_bounce_masses.data();
  for (amrex::MFIter mfi(state, false); mfi.isValid(); ++mfi) {
    auto const batch = m_batches.find(mfi.index());
    if (batch == m_batches.end()) {
      continue;
    }
    int const begin = batch->second.offset;
    int const count = batch->second.count;
    auto const field = state[mfi].array();
    amrex::ParallelFor(count, [=] AMREX_GPU_DEVICE(int index) noexcept {
      auto const& job = jobs[begin + index];
      double mass = job.direct_volume > 0.0
                        ? job.direct_volume * direct[job.direct_index]
                        : 0.0;
      for (int contribution = job.first_bounce; contribution < job.end_bounce;
           ++contribution) {
        mass += bounce[contribution];
      }
      field(job.cell[0], job.cell[1], job.cell[2], job.component) =
          EncodePopulation(mass / job.target_volume, job.rest_weight);
    });
  }
  amrex::Gpu::streamSynchronizeAll();
}

} // namespace lbm3d::ibm
