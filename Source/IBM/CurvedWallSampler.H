#ifndef LBM3D_CURVED_WALL_SAMPLER_H_
#define LBM3D_CURVED_WALL_SAMPLER_H_
#include <Distribution.H>
#include <EbTransportData.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_ParallelDescriptor.H>
#include <vector>
namespace lbm3d {
class PhysicalPopulationReader;
namespace ibm {
// Source cells belong to the current finest layout. Interpolation and wall
// stress belong to the facet owner, independent of the source partition.
class CurvedWallSampler {
public:
  using Cell = case_io::CellIndex;
  using Point = case_io::Point3;
  struct Source {
    Cell cell;
    int local;
  };
  struct Link {
    int slot;
    double weight;
  };
  struct Row {
    Point normal;
    double area, distance;
    int begin, end;
  };
  struct Macro {
    double rho;
    Point velocity;
  };
  struct Target {
    Point impulse;
    double stress, rho;
  };
  CurvedWallSampler(std::vector<case_io::WallStencil> const& stencils,
                    DistributionFab const& state);
  void Prepare(DistributionFab const& state,
               PhysicalPopulationReader const& physical, double tau);
  void Check() const;
  auto const& Targets() const { return m_targets; }
#if LBM_ENABLE_TEST_HOOKS
  // Reuse old-state macros after the normal exchange for the work audit.
  auto const& SampleRows() const { return m_rows; }
  auto const& SampleLinks() const { return m_links; }
  auto const& SampleValues() const { return m_values; }
#endif
  std::array<double, 4> LocalSummary() const;

private:
  struct Peers {
    std::vector<int> counts, offsets, active;
    amrex::Gpu::PinnedVector<Macro> buffer;
    void Allocate();
  };
  Peers m_send, m_recv;
  int m_tag;
  std::vector<MPI_Request> m_pending;
  std::vector<Cell> m_facets;
  amrex::Gpu::DeviceVector<Source> m_sources;
  amrex::Gpu::DeviceVector<int> m_exports;
  amrex::Gpu::DeviceVector<Link> m_links;
  amrex::Gpu::DeviceVector<Row> m_rows;
  amrex::Gpu::DeviceVector<Macro> m_values, m_packed;
  amrex::Gpu::DeviceVector<Target> m_targets;
  amrex::Gpu::DeviceVector<int> m_failed;
  amrex::Gpu::PinnedVector<int> m_status;
};
} // namespace ibm
} // namespace lbm3d
#endif
