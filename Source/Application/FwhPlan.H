#ifndef LBM3D_FWH_PLAN_H_
#define LBM3D_FWH_PLAN_H_
#include "FwhSampling.H"
#include <AMReX_GpuContainers.H>
#include <AMReX_ParallelDescriptor.H>

namespace lbm3d::fwh {
// Record on the sampling stream. Resolve only after an existing export
// synchronization or completed sample validation, never fence for timing.
struct DeviceInterval {
  cudaEvent_t begin{}, end{};
  double seconds = 0;
  void Start();
  void Stop();
  void Collect();
  ~DeviceInterval();
};
struct LevelPlan {
  DeviceInterval gather, independent, dependent;
  double build = 0, wait = 0, export_stage = 0, import_stage = 0;
  using Index = amrex::Long;
  struct Source {
    int local, i, j, k;
  };
  struct Link {
    Index slot;
    double weight;
  };
  struct Row {
    Index begin, end, output;
  };
  struct Batch {
    std::vector<int> groups;
    Index start, count;
    int peer;
    bool Active(std::vector<Group> const&, int step) const;
  };
  struct Segment {
    Index start, local, remote, output;
  };
  std::vector<Group> groups;
  std::vector<Segment> segments;
  std::vector<Batch> reads, sends, receives;
  std::vector<MPI_Request> pending;
  // Sticky failure: validation aborts before any invalid round is delivered.
  amrex::Gpu::DeviceVector<int> failed = amrex::Gpu::DeviceVector<int>(1, 0);
  amrex::Gpu::PinnedVector<int> status = amrex::Gpu::PinnedVector<int>(1);
  amrex::Gpu::DeviceVector<Source> sources;
  amrex::Gpu::DeviceVector<Row> rows;
  amrex::Gpu::DeviceVector<Link> links;
  amrex::Gpu::DeviceVector<Index> exports;
  amrex::Gpu::DeviceVector<Macro> values, packed, output;
  amrex::Gpu::PinnedVector<Macro> send, receive;
  amrex::DistributionMapping mapping;
  std::vector<amrex::DistributionMapping> mappings;
  std::vector<LBM3D const*> solvers;
  amrex::BoxArray boxes;
  double dt = 0.;
  int tag = -1, last = -1;
  Statistics stats;
  void Build(LoadedCasePackage const&, OutputMask const&);
  void Sample(LBM3D const&, Receiver const&);
};
} // namespace lbm3d::fwh
#endif
