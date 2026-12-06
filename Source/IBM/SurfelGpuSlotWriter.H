#ifndef LBM3D_IBM_SURFEL_GPU_SLOT_WRITER_H_
#define LBM3D_IBM_SURFEL_GPU_SLOT_WRITER_H_

#include "SurfelSlotValues.H"

#include <Distribution.H>

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_GpuContainers.H>

#include <map>

namespace lbm3d::ibm {

// One fixed AA parity: static targets and contribution order live on device.
class SurfelGpuSlotWriter {
public:
  SurfelGpuSlotWriter(SurfelSlotPlan const& plan, amrex::BoxArray const& boxes,
                      amrex::DistributionMapping const& mapping);

  void Prepare(std::vector<double> const& post_collision,
               std::vector<BounceSlotMass> const& bounce);
  void Apply(DistributionFab& state) const;

  // Trivially copyable device plan record.
  struct SlotJob {
    std::array<int, 3> cell;
    int component;
    int direct_index;
    int first_bounce;
    int end_bounce;
    double direct_volume;
    double target_volume;
    double rest_weight;
  };

private:
  struct BoxBatch {
    int offset;
    int count;
  };

  std::map<int, BoxBatch> m_batches;
  amrex::Gpu::DeviceVector<SlotJob> m_jobs;
  amrex::Gpu::DeviceVector<double> m_direct_values;
  amrex::Gpu::DeviceVector<double> m_bounce_masses;
  amrex::Gpu::PinnedVector<double> m_host_bounce_masses;
};

} // namespace lbm3d::ibm

#endif
