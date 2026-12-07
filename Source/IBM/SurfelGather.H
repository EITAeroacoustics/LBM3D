#ifndef LBM3D_IBM_SURFEL_GATHER_H_
#define LBM3D_IBM_SURFEL_GATHER_H_

#include "SurfelRoutes.H"

#include <array>
#include <functional>
#include <vector>

namespace lbm3d::ibm {

struct SurfelSample {
  double post_collision_population;
  double rho;
  std::array<double, 3> velocity;
};

struct SurfelRequest {
  std::array<int, 3> source_cell;
  int incoming_direction;
};

struct SurfelGatherPlan {
  std::vector<SurfelSupportRoute> routes;
  std::vector<SurfelRequest> route_requests;
  // Local routes use -1; remote routes address one deduplicated request.
  std::vector<int> remote_request_for_route;
  // Offsets group requests by peer rank. Outgoing requests address local
  // Surfel records; incoming requests address cells owned by this rank.
  std::vector<int> outgoing_offsets;
  std::vector<int> outgoing_route_indices;
  std::vector<int> incoming_offsets;
  std::vector<SurfelRequest> incoming_requests;
  // Incoming remote requests are followed by this rank's local routes.
  std::vector<SurfelRequest> sample_requests;
  std::vector<int> local_sample_for_route;
};

// Reuses the fixed-size buffers of one static gather plan across steps.
struct SurfelGatherWorkspace {
  explicit SurfelGatherWorkspace(SurfelGatherPlan const& plan);

  std::vector<SurfelSample> local_values;
  std::vector<double> send_data;
  std::vector<double> receive_data;
  std::vector<int> send_counts;
  std::vector<int> send_offsets;
  std::vector<int> receive_counts;
  std::vector<int> receive_offsets;
  std::vector<SurfelSample> values;
};

// Collective across the current AMReX MPI communicator. No run-time field
// values are exchanged while constructing this static request plan.
SurfelGatherPlan
BuildSurfelGatherPlan(std::vector<SurfelBoxData> const& local_boxes,
                      amrex::BoxArray const& boxes,
                      amrex::DistributionMapping const& mapping);

// Collective sparse exchange. The callback fills one batch of samples from
// source cells owned by this rank; output follows plan.routes.
std::vector<SurfelSample> const& GatherSurfelSamples(
    SurfelGatherPlan const& plan,
    std::function<void(std::vector<SurfelRequest> const&,
                       std::vector<SurfelSample>&)> const& sample,
    SurfelGatherWorkspace& workspace);

} // namespace lbm3d::ibm

#endif
