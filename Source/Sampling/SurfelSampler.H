#ifndef LBM3D_SURFEL_SAMPLER_H_
#define LBM3D_SURFEL_SAMPLER_H_
#include "SurfaceSupport.H"
#include "CentroidBudget.H"
#include <optional>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace lbm3d {
struct SampleStorage;
class LBM3D;
class OutputMask;
// Each local box has one packed CSR table. Offsets index the identically
// grown, cell-centred moment shell including its MPI ghost region.
struct DeviceCentroids;
struct MomentGrid;
struct MomentFrame;
struct CentroidTable : SurfaceStencil {
  std::shared_ptr<DeviceCentroids const> resident;
  // Box and row count survive CSR upload and geometry release.
  int box_id;
  std::size_t rows;
  struct FacetId {
    std::uint64_t subcell;
    amrex::Long offset;
  };
  std::vector<FacetId> diagnostics;
};

// Static local facet vertices and the boxes needed for their density stencil.
// Created only if a surface is written. Fluid fields are resampled each frame.
struct SurfaceSamplingPlan {
  std::vector<SurfelBoxData> facets;
  std::shared_ptr<MomentGrid const> grid;
  // Only the fixed single-wall observer can lend this exact plan's results.
  std::weak_ptr<MomentFrame> wall_frame;
  std::string label;
  std::vector<CentroidTable> tables;
  // One local FAB index per facet block. Rebind when walls join a grid.
  std::vector<int> local_patches;
  std::size_t local_facets = 0, largest_block = 0;
  // Only host-resident CSR tables need streaming space. All blocks,
  // including device-resident ones, still contribute to largest_block.
  struct StagingSize {
    std::size_t starts = 0, offsets = 0, narrow = 0;
    void Include(SurfaceStencil const& table);
  } staging;

  // Once geometry and stencils are materialized, sampling only needs
  // facet order and diagnostic IDs.
  void ReleaseVertices(amrex::BoxArray const& boxes) {
    for (std::size_t i = 0; i < facets.size(); ++i) {
      auto& block = facets[i].facets;
      if (block.empty())
        continue;
      // Shared-grid binding can happen later. The original grown box
      // already has the layout of the eventual local moment FAB.
      auto const shell =
          amrex::grow(boxes[tables[i].box_id], surface_ghost_cells);
      auto& ids = tables[i].diagnostics;
      ids.reserve(block.size());
      for (auto const& facet : block)
        ids.push_back(
            {facet.subcell_id, shell.index(amrex::IntVect(facet.surfel_cell))});
      std::vector<SurfelFacetData>{}.swap(block);
    }
    decltype(facets){}.swap(facets);
  }
};

// With deferred_selection, bind the accumulated patches via ShareMomentGrid
// before sampling. The caller owns the plan for a fixed layout and partition.
// Each batch follows exactly the box and facet order supplied at construction.
SurfaceSamplingPlan MakeSurfaceSamplingPlan(
    amrex::Geometry const&, amrex::BoxArray const&,
    amrex::DistributionMapping const&, OutputMask const&, int level,
    std::vector<SurfelBoxData> facets, std::string label,
    std::vector<SurfelBoxData> const* all_bodies = nullptr,
    SupportSearch search = SupportSearch::Standard,
    std::optional<std::vector<SurfaceStencil>> prepared = {},
    std::vector<int>* deferred_selection = nullptr,
    std::vector<FacetProjection> const* projections = nullptr);
// Only for fixed walls of one source partition. Union the already global
// patch selections once, without changing any per-facet interpolation table.
void ShareMomentGrid(std::vector<SurfaceSamplingPlan*> const& plans,
                     amrex::BoxArray const&, amrex::DistributionMapping const&,
                     std::vector<int> needed = {});
// Return logical device bytes cached. Tables above the budget stay on host.
std::size_t CacheCentroids(SurfaceSamplingPlan&, std::size_t budget);
// Local elapsed wall time. GPU stages include launch and associated waits.
struct MomentCost {
  double shell = 0, halo = 0, reconstruction = 0;
};
// One observer owns one serial workspace. Begin each synchronized frame
// before visiting its walls. Only storage survives a frame boundary.
// Plan, mask and distribution stay fixed for the observation. Density and
// [rho,u,v,w] are in lattice units, packed in local box then facet order.
// Samples are borrowed until the next sample with this workspace. Inactive
// ranks still participate in the same halo and validation collectives.
struct MomentFrame {
  MomentFrame();
  ~MomentFrame();
  MomentFrame(MomentFrame const&) = delete;
  MomentFrame& operator=(MomentFrame const&) = delete;
  void Begin();
  void AddStorage(SampleStorage& bytes, SurfaceSamplingPlan const& plan) const;
  struct Storage;
  std::unique_ptr<Storage> const storage;
};
std::span<double const> SampleSurfaceDensity(LBM3D const& finest,
                                             OutputMask const& mask,
                                             int finest_level,
                                             SurfaceSamplingPlan const& plan,
                                             MomentFrame&);
// Owner supplies synchronized, source-corrected [rho,u,v,w] on the plan grid.
std::span<double const> SampleRegionMoments(amrex::MultiFab const& moments,
                                            int step, OutputMask const& mask,
                                            int level,
                                            SurfaceSamplingPlan const& plan,
                                            MomentCost& cost, MomentFrame&);
// Interleaved density and absolute velocity, in local facet order.
std::span<double const> SampleSurfaceMoments(LBM3D const&, OutputMask const&,
                                             int, SurfaceSamplingPlan const&,
                                             MomentCost&, MomentFrame&);
} // namespace lbm3d
#endif
