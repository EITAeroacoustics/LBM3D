#include "SurfelGather.H"
#include "MpiOffsets.H"

#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <array>
#include <limits>
#include <map>
#include <utility>

namespace lbm3d::ibm {
namespace {

void PackSample(std::vector<double>& buffer, int index,
                SurfelSample const& sample) {
  int const offset = 5 * index;
  buffer[offset] = sample.post_collision_population;
  buffer[offset + 1] = sample.rho;
  for (int d = 0; d < 3; ++d) {
    buffer[offset + 2 + d] = sample.velocity[d];
  }
}

SurfelSample UnpackSample(std::vector<double> const& buffer, int index) {
  int const offset = 5 * index;
  return {buffer[offset],
          buffer[offset + 1],
          {buffer[offset + 2], buffer[offset + 3], buffer[offset + 4]}};
}

} // namespace

using detail::MpiCounts;
using detail::MpiDisplacements;

SurfelGatherPlan
BuildSurfelGatherPlan(std::vector<SurfelBoxData> const& local_boxes,
                      amrex::BoxArray const& boxes,
                      amrex::DistributionMapping const& mapping) {
  SurfelGatherPlan plan;
  plan.routes = BuildSurfelRoutes(local_boxes, boxes, mapping);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      plan.routes.size() <= std::size_t(std::numeric_limits<int>::max() / 5),
      "Surfel gather route count exceeds MPI displacement capacity.");
  plan.route_requests.reserve(plan.routes.size());
  for (SurfelSupportRoute const& route : plan.routes) {
    auto const& direction =
        local_boxes[route.local_box_index].directions[route.direction_index];
    plan.route_requests.push_back(
        {direction.supports[route.support_index].source_cell,
         direction.incoming_direction});
  }
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const my_rank = amrex::ParallelDescriptor::MyProc();
  MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();
  std::vector<std::vector<int>> by_rank(ranks);
  std::vector<std::map<std::array<int, 4>, int>> requests_by_rank(ranks);
  plan.remote_request_for_route.assign(plan.routes.size(), -1);
  for (int index = 0; index < plan.routes.size(); ++index) {
    int const source_rank = plan.routes[index].source_rank;
    if (source_rank != my_rank) {
      auto const& source = plan.route_requests[index];
      std::array<int, 4> const key{source.source_cell[0], source.source_cell[1],
                                   source.source_cell[2],
                                   source.incoming_direction};
      auto [entry, inserted] = requests_by_rank[source_rank].emplace(
          key, by_rank[source_rank].size());
      if (inserted) {
        by_rank[source_rank].push_back(index);
      }
      plan.remote_request_for_route[index] = entry->second;
    }
  }
  plan.outgoing_offsets.resize(ranks + 1);
  for (int rank = 0; rank < ranks; ++rank) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        by_rank[rank].size() <=
            std::size_t(std::numeric_limits<int>::max() / 5 -
                        plan.outgoing_offsets[rank]),
        "Surfel gather outgoing requests exceed MPI displacement capacity.");
    plan.outgoing_offsets[rank + 1] =
        plan.outgoing_offsets[rank] + by_rank[rank].size();
    plan.outgoing_route_indices.insert(plan.outgoing_route_indices.end(),
                                       by_rank[rank].begin(),
                                       by_rank[rank].end());
  }
  for (int index = 0; index < plan.routes.size(); ++index) {
    if (plan.remote_request_for_route[index] >= 0) {
      plan.remote_request_for_route[index] +=
          plan.outgoing_offsets[plan.routes[index].source_rank];
    }
  }
  std::vector<int> send_data(4 * plan.outgoing_route_indices.size());
  for (int request = 0; request < plan.outgoing_route_indices.size();
       ++request) {
    auto const& source =
        plan.route_requests[plan.outgoing_route_indices[request]];
    for (int d = 0; d < 3; ++d) {
      send_data[4 * request + d] = source.source_cell[d];
    }
    send_data[4 * request + 3] = source.incoming_direction;
  }

  std::vector<int> incoming_counts(ranks);
  auto const outgoing_counts = MpiCounts(plan.outgoing_offsets, 1);
  BL_MPI_REQUIRE(MPI_Alltoall(outgoing_counts.data(), 1, MPI_INT,
                              incoming_counts.data(), 1, MPI_INT, comm));
  plan.incoming_offsets.resize(ranks + 1);
  for (int rank = 0; rank < ranks; ++rank) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        incoming_counts[rank] >= 0 &&
            incoming_counts[rank] <= std::numeric_limits<int>::max() / 5 -
                                         plan.incoming_offsets[rank],
        "Surfel gather incoming requests exceed MPI displacement capacity.");
    plan.incoming_offsets[rank + 1] =
        plan.incoming_offsets[rank] + incoming_counts[rank];
  }
  std::vector<int> recv_data(4 * plan.incoming_offsets.back());
  auto const send_counts = MpiCounts(plan.outgoing_offsets, 4);
  auto const send_offsets = MpiDisplacements(plan.outgoing_offsets, 4);
  auto const recv_counts = MpiCounts(plan.incoming_offsets, 4);
  auto const recv_offsets = MpiDisplacements(plan.incoming_offsets, 4);
  BL_MPI_REQUIRE(MPI_Alltoallv(send_data.data(), send_counts.data(),
                               send_offsets.data(), MPI_INT, recv_data.data(),
                               recv_counts.data(), recv_offsets.data(), MPI_INT,
                               comm));
  plan.incoming_requests.resize(plan.incoming_offsets.back());
  for (int request = 0; request < plan.incoming_requests.size(); ++request) {
    plan.incoming_requests[request] = {{recv_data[4 * request],
                                        recv_data[4 * request + 1],
                                        recv_data[4 * request + 2]},
                                       recv_data[4 * request + 3]};
  }
  plan.sample_requests = plan.incoming_requests;
  plan.local_sample_for_route.assign(plan.routes.size(), -1);
  std::map<std::array<int, 4>, int> local_requests;
  for (int index = 0; index < plan.routes.size(); ++index) {
    if (plan.routes[index].source_rank == my_rank) {
      auto const& request = plan.route_requests[index];
      std::array<int, 4> const key{
          request.source_cell[0], request.source_cell[1],
          request.source_cell[2], request.incoming_direction};
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          plan.sample_requests.size() <
              std::size_t(std::numeric_limits<int>::max()),
          "Surfel gather local sample index exceeds int capacity.");
      auto [entry, inserted] =
          local_requests.emplace(key, plan.sample_requests.size());
      if (inserted) {
        plan.sample_requests.push_back(request);
      }
      plan.local_sample_for_route[index] = entry->second;
    }
  }
  return plan;
}

SurfelGatherWorkspace::SurfelGatherWorkspace(SurfelGatherPlan const& plan)
    : local_values(plan.sample_requests.size()),
      send_data(5 * plan.incoming_requests.size()),
      receive_data(5 * plan.outgoing_route_indices.size()),
      send_counts(MpiCounts(plan.incoming_offsets, 5)),
      send_offsets(MpiDisplacements(plan.incoming_offsets, 5)),
      receive_counts(MpiCounts(plan.outgoing_offsets, 5)),
      receive_offsets(MpiDisplacements(plan.outgoing_offsets, 5)),
      values(plan.routes.size()) {}

std::vector<SurfelSample> const& GatherSurfelSamples(
    SurfelGatherPlan const& plan,
    std::function<void(std::vector<SurfelRequest> const&,
                       std::vector<SurfelSample>&)> const& sample,
    SurfelGatherWorkspace& workspace) {
  MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();
  auto& local_values = workspace.local_values;
  sample(plan.sample_requests, local_values);
  auto& send_data = workspace.send_data;
  for (int request = 0; request < plan.incoming_requests.size(); ++request) {
    PackSample(send_data, request, local_values[request]);
  }
  auto& recv_data = workspace.receive_data;
  BL_MPI_REQUIRE(
      MPI_Alltoallv(send_data.data(), workspace.send_counts.data(),
                    workspace.send_offsets.data(), MPI_DOUBLE, recv_data.data(),
                    workspace.receive_counts.data(),
                    workspace.receive_offsets.data(), MPI_DOUBLE, comm));

  auto& values = workspace.values;
  int const my_rank = amrex::ParallelDescriptor::MyProc();
  for (int index = 0; index < plan.routes.size(); ++index) {
    SurfelSupportRoute const& route = plan.routes[index];
    if (route.source_rank == my_rank) {
      values[index] = local_values[plan.local_sample_for_route[index]];
    } else {
      values[index] =
          UnpackSample(recv_data, plan.remote_request_for_route[index]);
    }
  }
  return values;
}

} // namespace lbm3d::ibm
