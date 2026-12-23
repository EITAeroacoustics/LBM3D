#ifndef LBM3D_SOLID_COARSENING_H_
#define LBM3D_SOLID_COARSENING_H_

#include "EbSurface.H"

namespace lbm3d::preprocess {
// Local guard flags come from the distributed EB2 edge and surface checks.
// The caller visits levels from finest to coarsest, after applying the child
// mask. Return the number of unmarked boxes after global agreement.
amrex::Long MarkSolidGuards(EbSurface const& surface,
                            amrex::AmrMesh const& mesh, int level,
                            EbGuardFlags& guards);
void CheckFinestTransport(EbSurface const& surface, amrex::AmrMesh const& mesh);
} // namespace lbm3d::preprocess
#endif
