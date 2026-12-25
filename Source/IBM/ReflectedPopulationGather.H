#ifndef LBM3D_IBM_REFLECTED_POPULATION_GATHER_H_
#define LBM3D_IBM_REFLECTED_POPULATION_GATHER_H_

#include "ReflectedStorage.H"
#include "ReflectedExchange.H"
#include <BoundaryPlan.H>
#include <PopulationMessages.H>
#include "PostCollisionCellSampler.H"

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

namespace lbm3d::ibm {
namespace detail {
class CurvedWall;
}

// A reflected source also needs postcollision values at the neighbors in its
// gradient stencil. Resolve those cells against the solver's current mapping,
// not the preprocessing rank layout. Request each remote cell once and send
// only requested directions through pinned host buffers. Device results follow
// Cells() and are valid until the next Gather on the same stream. Only
// requested directions are defined in remote cell values.
class ReflectedPopulationGather {
public:
  using CellIndex = std::array<int, 3>;
  class DirectionMask {
    int m_bits = 0;

  public:
    void Add(int direction);
    void Merge(DirectionMask other) noexcept { m_bits |= other.m_bits; }
    int Bits() const noexcept { return m_bits; }
  };

  struct DirectionRequest {
    DirectionRequest(CellIndex cell, int direction, bool odd_only = false)
        : cell(cell) {
      all.Add(direction);
      if (!odd_only)
        even = all;
    }
    DirectionRequest(CellIndex cell, DirectionMask common)
        : cell(cell), all(common), even(common) {}
    DirectionRequest(CellIndex cell, DirectionMask common,
                     DirectionMask additional_odd)
        : DirectionRequest(cell, common) {
      all.Merge(additional_odd);
    }

    CellIndex cell;
    // Only an implicit predecessor on the odd AA step can add directions.
    DirectionMask all, even;
  };

  // The transport plan has a closed request set. Standalone clients
  // may additionally inspect any direction of locally owned cells.
  enum class LocalValues { All, Requested };
  using Staging = lbm3d::detail::ExchangeStaging<double>;
  // A supplied workspace must outlive this plan. Reuse its device buffer
  // only on the unpack stream or after synchronizing that stream.
  // Optional output records AMReX box indices in Cells() order for setup.
  ReflectedPopulationGather(DistributionFab const& distribution,
                            std::vector<DirectionRequest> requested_values,
                            LocalValues local_values = LocalValues::All,
                            Staging* workspace = nullptr,
                            std::vector<int>* cell_grids = nullptr);

  std::vector<CellIndex> const& Cells() const noexcept { return m_cells; }

  // Call after all consumers have bound their indices. Cells() is then
  // empty, while Gather still returns values in the original order.
  void ReleaseCellMetadata() { decltype(m_cells)().swap(m_cells); }

  amrex::Gpu::DeviceVector<PostCollisionCellValues> const&
  Gather(PhysicalPopulationReader const& physical, amrex::Real tau,
         bool old_step_even = false, detail::CurvedWall* wall = nullptr);

  // Linear population index. Negative slots encode -1-index in the
  // consumer array, nonnegative pack slots refer to the export array.
  using DirectionSlot = int;

  void AddStorage(detail::ReflectedStorage& bytes) const {
    m_sampler->AddStorage(bytes);
    m_odd.exchange.AddStorage(bytes);
    m_even.exchange.AddStorage(bytes);
    bytes.host += detail::PayloadBytes(m_cells);
    bytes.device += detail::PayloadBytes(m_values, m_even.pack, m_even.unpack,
                                         m_odd.pack, m_odd.unpack);
    bytes.device += m_staging.DeviceBytes();
    bytes.pinned += m_staging.PinnedBytes();
  }

private:
  std::vector<CellIndex> m_cells;
  std::unique_ptr<PostCollisionCellSampler> m_sampler;
  struct Plan {
    lbm3d::detail::BoundaryPlan<DirectionSlot> pack, unpack;
    detail::ReflectedExchange exchange;
  };
  Plan m_odd, m_even;
  bool m_shared_phase = false;
  amrex::Gpu::DeviceVector<PostCollisionCellValues> m_values;
  Staging m_staging;
  Staging* m_workspace = nullptr;
  Staging& Workspace() { return m_workspace ? *m_workspace : m_staging; }
};

} // namespace lbm3d::ibm

#endif
