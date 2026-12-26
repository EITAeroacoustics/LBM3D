#ifndef LBM3D_EB_SAMPLE_PLAN_H_
#define LBM3D_EB_SAMPLE_PLAN_H_

#include "GridOwners.H"
#include <string>

namespace lbm3d::preprocess {
struct EbLevelData;

// Collective on the generated finest layout, before either field is moved.
// Preflight stops after the audit. Only the writer needs the two-cell
// periodic sample graph and its compact AA counts on the I/O rank.
std::string AuditGeneratedTransport(EbLevelData const& data,
                                    amrex::Geometry const& geometry,
                                    EbNeighborhood need);
} // namespace lbm3d::preprocess
#endif
