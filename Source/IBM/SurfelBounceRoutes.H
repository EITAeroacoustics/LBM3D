#ifndef LBM3D_IBM_SURFEL_BOUNCE_ROUTES_H_
#define LBM3D_IBM_SURFEL_BOUNCE_ROUTES_H_

#include "SurfelBounce.H"

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>

#include <array>
#include <cstdint>
#include <vector>

namespace lbm3d::ibm {

struct BounceSlotKey {
  std::uint64_t triangle_id;
  std::array<int, 3> surfel_cell;
  std::array<int, 3> target_cell;
  int outgoing_direction;
};

struct BounceSlotMass {
  BounceSlotKey key;
  std::array<int, 3> slot_cell;
  int slot_component;
  double mass;
};

// Built once per AA parity and case mapping. Static keys follow the package's
// local direction/support order; each time step exchanges only masses.
struct SurfelBounceRoutePlan {
  bool odd_step;
  std::vector<BounceSlotKey> source_keys;
  std::vector<int> local_indices;
  std::vector<int> send_offsets;
  std::vector<int> send_indices;
  std::vector<int> receive_offsets;
  std::vector<BounceSlotKey> receive_keys;
  // Sorted indices into local_indices followed by receive_keys.
  std::vector<int> sorted_indices;
};

SurfelBounceRoutePlan
BuildSurfelBounceRoutePlan(std::vector<SurfelBoxData> const& local_boxes,
                           amrex::BoxArray const& boxes,
                           amrex::DistributionMapping const& mapping,
                           amrex::Geometry const& geometry, bool odd_step);

// Static, sorted slot addresses corresponding to RouteSurfelBounceMass output.
std::vector<BounceSlotMass>
BounceSlotAddresses(SurfelBounceRoutePlan const& plan,
                    amrex::Geometry const& geometry);

// Collective sparse exchange. Output remains one record per Surfel support;
// the slot owner sorts the stable keys before any population sums.
std::vector<BounceSlotMass>
RouteSurfelBounceMass(SurfelBounceRoutePlan const& plan,
                      std::vector<BounceContribution> const& contributions,
                      amrex::Geometry const& geometry);

} // namespace lbm3d::ibm

#endif
