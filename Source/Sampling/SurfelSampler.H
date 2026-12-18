#ifndef LBM3D_SURFEL_SAMPLER_H_
#define LBM3D_SURFEL_SAMPLER_H_
#include <SurfelData.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <array>
#include <memory>
#include <string>
#include <vector>

namespace lbm3d {
class LBM3D;
class OutputMask;
// Each local box has one packed CSR table. Offsets index the identically
// grown, cell-centred moment shell including its MPI ghost region.
inline constexpr int surface_ghost_cells = 3;
struct DeviceCentroids;
struct CentroidTable {
  std::shared_ptr<DeviceCentroids const> resident;
  std::vector<std::size_t> starts{0};
  std::vector<int> offsets;
  std::vector<double> weights;
};

// Static local facet vertices and the boxes needed for their density stencil.
// Created only if a surface is written. Fluid fields are resampled each frame.
struct SurfaceSamplingPlan {
  std::vector<SurfelBoxData> facets;
  amrex::BoxArray patches;
  amrex::DistributionMapping mapping;
  std::vector<int> selected_to_original;
  std::vector<int> original_to_selected;
  std::string label;
  std::vector<CentroidTable> tables;
};

// The caller owns the plan for a fixed layout and partition. Each batch
// follows exactly the box and facet order supplied at construction.
enum class SupportSearch { Standard, VisibleThreeCellRetry };
SurfaceSamplingPlan
MakeSurfaceSamplingPlan(amrex::Geometry const&, amrex::BoxArray const&,
                        amrex::DistributionMapping const&, OutputMask const&,
                        int level, std::vector<SurfelBoxData> facets,
                        std::string label,
                        std::vector<SurfelBoxData> const* all_bodies = nullptr,
                        SupportSearch search = SupportSearch::Standard);
std::vector<std::vector<double>>
SampleSurfaceDensity(LBM3D const& finest, OutputMask const& mask,
                     int finest_level, SurfaceSamplingPlan const& plan);
// Same projected polygon fan used by the density and acoustic paths.
std::array<double, 3> FacetCentroid(SurfelFacetData const&,
                                    double* area = nullptr);
// Return logical device bytes cached. Tables above the budget stay on host.
std::size_t CacheCentroids(SurfaceSamplingPlan&, std::size_t budget);
// Local elapsed wall time. GPU stages include launch and associated waits.
struct MomentCost {
  double shell = 0, halo = 0, reconstruction = 0;
};
// Scoped to one synchronized state and one finest-level distribution.
// Only the most recent shell is live, even for disjoint bodies.
struct MomentFrame {
  amrex::MultiFab field;
  SurfaceSamplingPlan const* layout = nullptr;
  LBM3D const* owner = nullptr;
  OutputMask const* mask = nullptr;
  int level = -1, step = -1;
};
// Owner supplies synchronized, source-corrected [rho,u,v,w] on the plan grid.
std::vector<std::vector<double>>
SampleRegionMoments(amrex::MultiFab const& moments, int step,
                    OutputMask const& mask, int level,
                    SurfaceSamplingPlan const& plan, MomentCost& cost);
// Interleaved density and absolute velocity, in local facet order.
std::vector<std::vector<double>>
SampleSurfaceMoments(LBM3D const&, OutputMask const&, int,
                     SurfaceSamplingPlan const&, MomentCost&, MomentFrame&);
} // namespace lbm3d
#endif
