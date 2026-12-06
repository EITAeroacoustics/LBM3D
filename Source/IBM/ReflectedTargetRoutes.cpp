#include "ReflectedTargetRoutes.H"

#include "SurfelGrid.H"

#include <D3Q19.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <tuple>
#include <type_traits>
#include <utility>

namespace lbm3d::ibm {
namespace {

std::vector<int> Counts(std::vector<int> const& offsets, int stride) {
  std::vector<int> counts(offsets.size() - 1);
  for (std::size_t rank = 0; rank < counts.size(); ++rank) {
    counts[rank] = stride * (offsets[rank + 1] - offsets[rank]);
  }
  return counts;
}

std::vector<int> Displacements(std::vector<int> const& offsets, int stride) {
  std::vector<int> displacements(offsets.size() - 1);
  for (std::size_t rank = 0; rank < displacements.size(); ++rank) {
    displacements[rank] = stride * offsets[rank];
  }
  return displacements;
}

bool Before(ReflectedTargetRoute const& left,
            ReflectedTargetRoute const& right) {
  return std::tie(left.slot_cell, left.slot_component, left.source_cell,
                  left.incoming_direction, left.target_cell,
                  left.outgoing_direction) <
         std::tie(right.slot_cell, right.slot_component, right.source_cell,
                  right.incoming_direction, right.target_cell,
                  right.outgoing_direction);
}

ReflectedTargetRoute MakeRoute(case_io::CellIndex const& source_cell,
                               int incoming_direction,
                               case_io::TransportTargetData const& target,
                               int source_route_index, int source_rank,
                               amrex::Geometry const& geometry,
                               bool old_step_even) {
  ReflectedTargetRoute route;
  route.source_cell = source_cell;
  route.incoming_direction = incoming_direction;
  route.target_cell = target.target_cell;
  route.outgoing_direction = target.outgoing_direction;
  route.source_route_index = source_route_index;
  route.source_rank = source_rank;
  route.slot_cell = target.target_cell;
  if (old_step_even) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        detail::ShiftCell(target.target_cell, target.outgoing_direction, -1,
                          geometry, route.slot_cell),
        "Reflected target even AA slot leaves the physical domain.");
  }
  route.slot_component = old_step_even
                             ? d3q19::opposite[target.outgoing_direction]
                             : target.outgoing_direction;
  return route;
}

} // namespace

ReflectedTargetRoutes::ReflectedTargetRoutes(
    std::vector<case_io::TransportSourceData> const& local_sources,
    amrex::BoxArray const& boxes, amrex::DistributionMapping const& mapping,
    amrex::Geometry const& geometry, bool old_step_even) {
  static_assert(std::is_trivially_copyable_v<ReflectedTargetRoute>);
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const my_rank = amrex::ParallelDescriptor::MyProc();
  MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();
  std::vector<std::vector<int>> by_rank(ranks);
  std::vector<case_io::TransportSourceData const*> sorted_sources;
  sorted_sources.reserve(local_sources.size());
  std::size_t route_count = 0;
  for (auto const& source : local_sources) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        detail::OwnerOfCell(source.source_cell, boxes, mapping) == my_rank,
        "Reflected source must belong to its current MPI rank.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        source.targets.size() <= std::size_t(std::numeric_limits<int>::max() /
                                             sizeof(ReflectedTargetRoute)) -
                                     route_count,
        "Too many reflected routes for MPI_Alltoallv.");
    route_count += source.targets.size();
    sorted_sources.push_back(&source);
  }
  std::sort(sorted_sources.begin(), sorted_sources.end(),
            [](auto const* left, auto const* right) {
              return std::tie(left->source_cell, left->incoming_direction) <
                     std::tie(right->source_cell, right->incoming_direction);
            });
  for (auto const* source : sorted_sources) {
    std::vector<case_io::TransportTargetData const*> sorted_targets;
    sorted_targets.reserve(source->targets.size());
    for (auto const& target : source->targets) {
      sorted_targets.push_back(&target);
    }
    std::sort(sorted_targets.begin(), sorted_targets.end(),
              [](auto const* left, auto const* right) {
                return std::tie(left->target_cell, left->outgoing_direction) <
                       std::tie(right->target_cell, right->outgoing_direction);
              });
    for (auto const* target : sorted_targets) {
      int const index = static_cast<int>(m_source_routes.size());
      auto route = MakeRoute(source->source_cell, source->incoming_direction,
                             *target, index, my_rank, geometry, old_step_even);
      int const owner = detail::OwnerOfCell(route.slot_cell, boxes, mapping);
      m_source_routes.push_back(route);
      if (owner == my_rank) {
        m_local_indices.push_back(index);
      } else {
        by_rank[owner].push_back(index);
      }
    }
  }
  m_send_offsets.resize(ranks + 1);
  for (int rank = 0; rank < ranks; ++rank) {
    m_send_offsets[rank + 1] =
        m_send_offsets[rank] + static_cast<int>(by_rank[rank].size());
    m_send_indices.insert(m_send_indices.end(), by_rank[rank].begin(),
                          by_rank[rank].end());
  }
  std::vector<ReflectedTargetRoute> send_routes;
  send_routes.reserve(m_send_indices.size());
  for (int index : m_send_indices) {
    send_routes.push_back(m_source_routes[index]);
  }
  auto const outgoing_counts = Counts(m_send_offsets, 1);
  std::vector<int> incoming_counts(ranks);
  BL_MPI_REQUIRE(MPI_Alltoall(outgoing_counts.data(), 1, MPI_INT,
                              incoming_counts.data(), 1, MPI_INT, comm));
  m_receive_offsets.resize(ranks + 1);
  for (int rank = 0; rank < ranks; ++rank) {
    std::size_t const next =
        std::size_t(m_receive_offsets[rank]) + incoming_counts[rank];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        next <= std::size_t(std::numeric_limits<int>::max() /
                            sizeof(ReflectedTargetRoute)),
        "Too many received reflected routes for MPI_Alltoallv.");
    m_receive_offsets[rank + 1] = static_cast<int>(next);
  }
  std::vector<ReflectedTargetRoute> receive_routes(m_receive_offsets.back());
  int const record_bytes = sizeof(ReflectedTargetRoute);
  auto const send_counts = Counts(m_send_offsets, record_bytes);
  auto const send_displacements = Displacements(m_send_offsets, record_bytes);
  auto const receive_counts = Counts(m_receive_offsets, record_bytes);
  auto const receive_displacements =
      Displacements(m_receive_offsets, record_bytes);
  BL_MPI_REQUIRE(MPI_Alltoallv(send_routes.data(), send_counts.data(),
                               send_displacements.data(), MPI_BYTE,
                               receive_routes.data(), receive_counts.data(),
                               receive_displacements.data(), MPI_BYTE, comm));
  m_target_routes.reserve(m_local_indices.size() + receive_routes.size());
  for (int index : m_local_indices) {
    m_target_routes.push_back(m_source_routes[index]);
  }
  for (int rank = 0; rank < ranks; ++rank) {
    for (int index = m_receive_offsets[rank];
         index < m_receive_offsets[rank + 1]; ++index) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          receive_routes[index].source_rank == rank &&
              detail::OwnerOfCell(receive_routes[index].slot_cell, boxes,
                                  mapping) == my_rank,
          "Reflected route reached the wrong AA slot owner.");
      m_target_routes.push_back(receive_routes[index]);
    }
  }
  m_sorted_indices.resize(m_target_routes.size());
  std::iota(m_sorted_indices.begin(), m_sorted_indices.end(), 0);
  std::sort(m_sorted_indices.begin(), m_sorted_indices.end(),
            [&](int left, int right) {
              return Before(m_target_routes[left], m_target_routes[right]);
            });
  std::vector<ReflectedTargetRoute> sorted;
  sorted.reserve(m_target_routes.size());
  for (int index : m_sorted_indices) {
    sorted.push_back(m_target_routes[index]);
  }
  m_target_routes = std::move(sorted);
  m_send_masses.resize(m_send_indices.size());
  m_receive_masses.resize(m_receive_offsets.back());
  m_unsorted_masses.resize(m_target_routes.size());
  m_target_masses.resize(m_target_routes.size());
  m_send_counts = Counts(m_send_offsets, 1);
  m_receive_counts = Counts(m_receive_offsets, 1);
}

std::vector<double> const&
ReflectedTargetRoutes::Route(std::vector<double> const& source_masses) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      source_masses.size() == m_source_routes.size(),
      "Reflected route masses must match source route order.");
  for (std::size_t index = 0; index < m_send_indices.size(); ++index) {
    m_send_masses[index] = source_masses[m_send_indices[index]];
  }
  BL_MPI_REQUIRE(MPI_Alltoallv(m_send_masses.data(), m_send_counts.data(),
                               m_send_offsets.data(), MPI_DOUBLE,
                               m_receive_masses.data(), m_receive_counts.data(),
                               m_receive_offsets.data(), MPI_DOUBLE,
                               amrex::ParallelDescriptor::Communicator()));
  std::size_t position = 0;
  for (int index : m_local_indices) {
    m_unsorted_masses[position++] = source_masses[index];
  }
  for (double mass : m_receive_masses) {
    m_unsorted_masses[position++] = mass;
  }
  for (std::size_t index = 0; index < m_sorted_indices.size(); ++index) {
    m_target_masses[index] = m_unsorted_masses[m_sorted_indices[index]];
  }
  return m_target_masses;
}

} // namespace lbm3d::ibm
