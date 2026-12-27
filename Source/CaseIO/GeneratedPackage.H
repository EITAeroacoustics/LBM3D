#ifndef LBM3D_GENERATED_PACKAGE_H_
#define LBM3D_GENERATED_PACKAGE_H_

#include "CasePackageWriter.H"
#include <EbTransportData.H>
#include <AMReX_LayoutData.H>

namespace amrex {
class AmrMesh;
}

namespace lbm3d::case_io {

// Internal CPU producer. Each level owns its local data right through its
// synchronous archive callbacks. The public SDK also accepts unordered data.
using SurfelLayout = amrex::LayoutData<SurfelBoxData>;
using TransportLayout = amrex::LayoutData<EbBlock>;
using FillLevel = std::function<SurfelLayout(
    int, amrex::BoxArray const&, amrex::DistributionMapping const&,
    amrex::Geometry const&, amrex::BoxArray const*)>;

// Collective. Return true for VisMF after checking the archive limits on
// every level. The same policy applies to --check-config and normal writes.
bool CheckGeneratedFieldLayout(amrex::AmrMesh const& mesh);

// Both operations borrow the current mesh for the duration of the call.
// Coarsening may replace boxes and ownership between calls.
void ValidateGeneratedGrid(amrex::AmrMesh const& mesh,
                           BoundaryConditions const& boundary,
                           BodyForce const& uniform_body_force,
                           bool sparse_layout, SpongeDefinition const& sponge);

void WriteGeneratedCasePackage(
    std::string const& directory, amrex::AmrMesh const& mesh,
    InitialMacroFill const& fill_macros, BoundaryConditions const& boundary,
    BodyForce const& uniform_body_force, FillLevel const& fill_surfels,
    bool sparse_layout, RefinedTransportWrite const& write_transport,
    unsigned surfel_write_threads, SpongeDefinition const& sponge,
    int eb_subdivisions, std::vector<BodyRegion> const& bodies);

void WriteGeneratedSurfels(std::string const& directory,
                           SurfelLayout const& blocks, unsigned write_threads);

void WriteGeneratedTransport(std::string const& directory, int level,
                             int subdivisions, amrex::Geometry const& geometry,
                             TransportLayout const& plans,
                             std::string const& samples);

} // namespace lbm3d::case_io
#endif
