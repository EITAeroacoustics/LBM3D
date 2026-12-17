#ifndef LBM3D_SURFEL_SAMPLER_H_
#define LBM3D_SURFEL_SAMPLER_H_
#include <SurfelData.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <array>
#include <vector>

namespace lbm3d {
class LBM3D;
class OutputMask;
struct CentroidRequest {
  std::array<double, 3> position;
  std::array<int, 3> first;
  std::array<int, 3> last;
};

// Static local facet vertices and the boxes needed for their density stencil.
// Created only if a surface is written. Fluid fields are resampled each frame.
struct SurfaceSamplingPlan {
  std::vector<SurfelBoxData> facets;
  amrex::BoxArray patches;
  amrex::DistributionMapping mapping;
  std::vector<int> selected_to_original;
  std::vector<int> original_to_selected;
  std::vector<std::vector<CentroidRequest>> requests;
};

// The caller owns the plan for a fixed layout and partition. Each batch
// follows exactly the box and facet order supplied at construction.
SurfaceSamplingPlan MakeSurfaceSamplingPlan(LBM3D const& finest,
                                            std::vector<SurfelBoxData> facets);
std::vector<std::vector<double>>
SampleSurfaceDensity(LBM3D const& finest, OutputMask const& mask,
                     int finest_level, SurfaceSamplingPlan const& plan);
} // namespace lbm3d
#endif
