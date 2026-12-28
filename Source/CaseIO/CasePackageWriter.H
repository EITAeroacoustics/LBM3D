#ifndef LBM3D_CASE_PACKAGE_WRITER_H_
#define LBM3D_CASE_PACKAGE_WRITER_H_

#include <BodyForce.H>
#include <BodyRegion.H>
#include <BoundaryConditions.H>
#include <RefinedLevelInput.H>
#include <SurfelData.H>
#include <SpongeData.H>

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>

#include <functional>
#include <string>
#include <vector>

namespace lbm3d {

// Write four FP64 macro components (rho, ux, uy, uz) in the selected case
// format after validating the complete field. Grid boxes are fixed; MPI
// ownership is chosen at read time for the solver's current resources.
void WriteCasePackage(std::string const& directory, amrex::Geometry const& geom,
                      amrex::MultiFab const& macro_field,
                      BoundaryConditions const& boundary,
                      BodyForce const& uniform_body_force,
                      amrex::IntVect const& blocking_factor,
                      amrex::IntVect const& max_grid_size,
                      SpongeDefinition const& sponge = {});

using InitialMacroFill =
    std::function<void(int, amrex::MultiFab&, amrex::Geometry const&)>;
using RefinedSurfelFill = std::function<std::vector<SurfelBoxData>(
    int, amrex::BoxArray const&, amrex::DistributionMapping const&,
    amrex::Geometry const&, amrex::BoxArray const*)>;
using RefinedTransportWrite = std::function<void(
    int, std::string const&, amrex::Geometry const&, amrex::BoxArray const&,
    amrex::DistributionMapping const&)>;

void ValidateRefinedGrid(amrex::Geometry const& coarse_geometry,
                         amrex::BoxArray const& coarse_boxes,
                         std::vector<RefinedLevelInput> const& refined_levels,
                         BoundaryConditions const& boundary,
                         BodyForce const& uniform_body_force,
                         bool sparse_layout, SpongeDefinition const& sponge);

// Collective. Enable the same callbacks on every rank. A callback must
// complete any internal communication before it returns or throws. Rank-local
// exceptions are reported on all ranks before the next package operation.
void WriteRefinedCasePackage(
    std::string const& directory, amrex::Geometry const& coarse_geometry,
    amrex::BoxArray const& coarse_boxes,
    amrex::DistributionMapping const& coarse_mapping,
    std::vector<RefinedLevelInput> const& refined_levels,
    InitialMacroFill const& fill_macros, BoundaryConditions const& boundary,
    BodyForce const& uniform_body_force, amrex::IntVect const& blocking_factor,
    amrex::IntVect const& max_grid_size,
    RefinedSurfelFill const& fill_surfels = {}, bool sparse_layout = false,
    RefinedTransportWrite const& write_transport = {},
    unsigned surfel_write_threads = 1, SpongeDefinition const& sponge = {},
    int eb_subdivisions = 0, std::vector<BodyRegion> const& bodies = {});

} // namespace lbm3d

#endif
