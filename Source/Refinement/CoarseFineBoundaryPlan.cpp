#include "CoarseFineBoundary.H"
#include "CoarseFineStateAccess.H"

#include <Distribution.H>
#include <LBM3D.H>

#include <AMReX_BoxList.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Gpu.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <utility>
#include <vector>

using namespace amrex;

namespace lbm3d {

using Access = detail::CoarseFineStateAccess;

namespace {

bool Covers(BoxArray const& covering, BoxArray const& required) {
  BoxList uncovered;
  for (int index = 0; index < required.size(); ++index) {
    covering.complementIn(uncovered, required[index]);
    if (!uncovered.isEmpty()) {
      return false;
    }
  }
  return true;
}

// Build a device mask once from the case's BoxArrays. Each mask FAB is local
// to an interface segment, so separated refined regions do not allocate a
// dense mask over their bounding box.
void FillCoverageMask(iMultiFab& mask, BoxArray const& included,
                      BoxArray const* excluded = nullptr) {
  for (MFIter mfi(mask, false); mfi.isValid(); ++mfi) {
    auto& fab = mask[mfi];
    Box const box = fab.box();
    std::vector<int> host(static_cast<std::size_t>(box.numPts()), 0);
    int const lo_x = box.smallEnd(0);
    int const lo_y = box.smallEnd(1);
    int const lo_z = box.smallEnd(2);
    int const nx = box.length(0);
    int const ny = box.length(1);
    auto paint = [&](BoxArray const& regions, int value) {
      for (auto const& intersection : regions.intersections(box)) {
        Box const& overlap = intersection.second;
        for (int k = overlap.smallEnd(2); k <= overlap.bigEnd(2); ++k) {
          for (int j = overlap.smallEnd(1); j <= overlap.bigEnd(1); ++j) {
            for (int i = overlap.smallEnd(0); i <= overlap.bigEnd(0); ++i) {
              auto const offset =
                  static_cast<std::size_t>(i - lo_x) +
                  static_cast<std::size_t>(nx) *
                      (static_cast<std::size_t>(j - lo_y) +
                       static_cast<std::size_t>(ny) * (k - lo_z));
              host[offset] = value;
            }
          }
        }
      }
    };
    paint(included, 1);
    if (excluded != nullptr) {
      paint(*excluded, 0);
    }
    Gpu::copy(Gpu::hostToDevice, host.begin(), host.end(), fab.dataPtr());
  }
}

} // namespace

void CoarseFineBoundary::ValidateGeometry(Geometry const& parent,
                                          Geometry const& fine) {
  Box expected_fine_domain = parent.Domain();
  expected_fine_domain.refine(2);
  bool same_physical_domain = true;
  for (int axis = 0; axis < 3; ++axis) {
    same_physical_domain = same_physical_domain &&
                           parent.ProbLo(axis) == fine.ProbLo(axis) &&
                           parent.ProbHi(axis) == fine.ProbHi(axis) &&
                           parent.isPeriodic(axis) == fine.isPeriodic(axis);
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      fine.Domain() == expected_fine_domain && same_physical_domain,
      "Fixed 2:1 refinement requires the fine index domain to refine the "
      "parent domain and both levels to share physical bounds and "
      "periodicity.");
}

void CoarseFineBoundary::ValidateLayout(BoxArray const& parent_boxes,
                                        BoxArray const& fine_boxes,
                                        BoxArray const& coarse_covered) {
  Long const fine_cells = fine_boxes.numPts();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      fine_cells % 8 == 0 && coarse_covered.numPts() == fine_cells / 8,
      "Fine boxes must contain complete eight-cell children at ratio 2:1.");
  BoxArray expected_fine_coverage = coarse_covered;
  expected_fine_coverage.refine(2);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      Covers(expected_fine_coverage, fine_boxes) &&
          Covers(fine_boxes, expected_fine_coverage),
      "Fine boxes must cover exactly the 2:1 refinement of the coarse "
      "covered cells.");
  for (int index = 0; index < coarse_covered.size(); ++index) {
    BoxList outside_parent;
    outside_parent.complementIn(amrex::grow(coarse_covered[index], 2),
                                parent_boxes);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        outside_parent.isEmpty(),
        "Fine coverage requires two valid parent cells on every coarse-fine "
        "side.");
  }
}

CoarseFineBoundary::CoarseFineBoundary(LBM3D& coarse, LBM3D& fine,
                                       BoxArray const& coarse_covered)
    : m_coarse(coarse), m_fine(fine) {
  auto const& parent_boxes = Access::State(coarse).boxArray();
  auto const& fine_boxes = Access::State(fine).boxArray();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      Access::IsInitialized(coarse) && Access::IsInitialized(fine) &&
          fine.TimeStep() * 2.0 == coarse.TimeStep() &&
          !Access::HasBodyForce(coarse) && !Access::HasBodyForce(fine),
      "CoarseFineBoundary requires initialized, unforced, aligned 2:1 AA "
      "levels with complete eight-cell fine children.");
  ValidateGeometry(coarse.DomainGeometry(), fine.DomainGeometry());
  ValidateLayout(parent_boxes, fine_boxes, coarse_covered);
  // Build a disjoint, one-parent-cell shell around every covered component.
  // It includes internal interfaces around coarse islands inside fine shells.
  BoxList shell;
  for (int index = 0; index < coarse_covered.size(); ++index) {
    BoxList outside;
    outside.complementIn(amrex::grow(coarse_covered[index], 1), coarse_covered);
    for (Box const& segment : outside) {
      BoxList unique;
      unique.complementIn(segment, shell);
      for (Box const& box : unique) {
        shell.push_back(box);
      }
    }
  }
  BoxArray shell_boxes(shell);
  // Keep the shell near the ranks supplying its two 19-component snapshots.
  DistributionMapping const default_mapping(shell_boxes);
  Vector<int> shell_owners = default_mapping.ProcessorMap();
  auto const& coarse_mapping = Access::State(coarse).DistributionMap();
  auto const& fine_mapping = Access::State(fine).DistributionMap();
  int const rank_count = ParallelDescriptor::NProcs();
  std::vector<Long> source_cells(rank_count);
  std::vector<int> source_ranks;
  for (int index = 0; index < shell_boxes.size(); ++index) {
    source_ranks.clear();
    auto count_source = [&](int rank, Long cells) {
      if (source_cells[rank] == 0) {
        source_ranks.push_back(rank);
      }
      source_cells[rank] += cells;
    };
    Box const coarse_needed = amrex::grow(shell_boxes[index], 2);
    for (auto const& intersection : parent_boxes.intersections(coarse_needed)) {
      count_source(coarse_mapping[intersection.first],
                   intersection.second.numPts());
    }
    Box const fine_needed =
        amrex::grow(amrex::refine(shell_boxes[index], 2), 2);
    for (auto const& intersection : fine_boxes.intersections(fine_needed)) {
      count_source(fine_mapping[intersection.first],
                   intersection.second.numPts());
    }
    std::sort(source_ranks.begin(), source_ranks.end());
    int owner = shell_owners[index];
    for (int rank : source_ranks) {
      if (source_cells[rank] > source_cells[owner]) {
        owner = rank;
      }
    }
    shell_owners[index] = owner;
    for (int rank : source_ranks) {
      source_cells[rank] = 0;
    }
  }
  DistributionMapping const shell_mapping(std::move(shell_owners));
  m_coarse_shell.define(shell_boxes, shell_mapping, d3q19::ndir, 2);
  m_coarse_valid_mask.define(shell_boxes, shell_mapping, 1, 2);
  FillCoverageMask(m_coarse_valid_mask, parent_boxes);
  m_coarse_donor_mask.define(shell_boxes, shell_mapping, 1, 2);
  FillCoverageMask(m_coarse_donor_mask, parent_boxes, &coarse_covered);
  // The gradient stencil may extend one cell beyond any shell segment. Use
  // the union here so changing how the same interface is tiled cannot alter
  // which donor neighbors contribute to a reconstructed population.
  BoxList gradient_regions;
  for (int index = 0; index < shell_boxes.size(); ++index) {
    gradient_regions.push_back(amrex::grow(shell_boxes[index], 1));
  }
  m_coarse_gradient_mask.define(shell_boxes, shell_mapping, 1, 2);
  FillCoverageMask(m_coarse_gradient_mask, BoxArray(gradient_regions));
  m_restrict_shell_values.define(shell_boxes, shell_mapping, d3q19::ndir, 0);
  BoxList restrict_boxes;
  Vector<int> restrict_owners;
  std::vector<int> restrict_parent_boxes;
  BoxArray grown_shell_boxes = shell_boxes;
  grown_shell_boxes.grow(1);
  for (int parent = 0; parent < parent_boxes.size(); ++parent) {
    BoxList candidates;
    auto intersections = grown_shell_boxes.intersections(parent_boxes[parent]);
    std::sort(intersections.begin(), intersections.end(),
              [](auto const& left, auto const& right) {
                return left.first < right.first;
              });
    for (auto const& intersection : intersections) {
      candidates.push_back(intersection.second);
    }
    for (Box const& region : removeOverlap(candidates)) {
      restrict_boxes.push_back(region);
      restrict_owners.push_back(coarse_mapping[parent]);
      restrict_parent_boxes.push_back(parent);
    }
  }
  m_restrict_parent_values.define(BoxArray(restrict_boxes),
                                  DistributionMapping(restrict_owners),
                                  d3q19::ndir, 1);
  m_restrict_shell_mask.define(m_restrict_parent_values.boxArray(),
                               m_restrict_parent_values.DistributionMap(), 1,
                               1);
  FillCoverageMask(m_restrict_shell_mask, shell_boxes);
  std::vector<int> local_parent_indices;
  for (int route_box : m_restrict_parent_values.IndexArray()) {
    int const parent = restrict_parent_boxes[route_box];
    int const local_parent = Access::State(coarse).localindex(parent);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        local_parent >= 0,
        "Coarse-fine restriction route must have a local parent box owner.");
    local_parent_indices.push_back(local_parent);
  }
  m_restrict_parent_local_index.resize(local_parent_indices.size());
  if (!local_parent_indices.empty()) {
    Gpu::copy(Gpu::hostToDevice, local_parent_indices.begin(),
              local_parent_indices.end(),
              m_restrict_parent_local_index.begin());
  }
  shell_boxes.refine(2);
  m_fine_first_step_snapshot.define(shell_boxes, shell_mapping, d3q19::ndir, 2);
  m_fine_transfer_stage.define(shell_boxes, shell_mapping, d3q19::ndir, 0);
  m_fine_valid_mask.define(shell_boxes, shell_mapping, 1, 2);
  FillCoverageMask(m_fine_valid_mask, fine_boxes);

  // The route buffer and its source FAB have the same owner rank. Convert
  // global BoxArray indices to this rank's const_arrays() indices once.
  auto bind_route_source = [](DirectionalRoute& route,
                              std::vector<int> const& source_box_index,
                              DistributionFab const& source) {
    std::vector<int> local_indices;
    local_indices.reserve(route.buffer->local_size());
    for (int route_box_index : route.buffer->IndexArray()) {
      int const local_index =
          source.localindex(source_box_index[route_box_index]);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          local_index >= 0,
          "Coarse-fine route buffer and source must have the same owner rank.");
      local_indices.push_back(local_index);
    }
    route.source_local_index.resize(local_indices.size());
    if (!local_indices.empty()) {
      Gpu::copy(Gpu::hostToDevice, local_indices.begin(), local_indices.end(),
                route.source_local_index.begin());
    }
  };

  m_fine_outgoing_routes.resize(d3q19::ndir);
  m_fine_incoming_routes.resize(d3q19::ndir);
  for (int q = 1; q < d3q19::ndir; ++q) {
    BoxList route_boxes;
    Vector<int> owners;
    std::vector<int> source_box_index;
    auto& route = m_fine_outgoing_routes[q];
    IntVect const shift(AMREX_D_DECL(d3q19::cx[q], d3q19::cy[q], d3q19::cz[q]));
    for (int index = 0; index < fine_boxes.size(); ++index) {
      Box shifted = fine_boxes[index];
      shifted.shift(shift);
      BoxList outside;
      outside.complementIn(shifted, fine_boxes);
      for (Box const& segment : outside) {
        route_boxes.push_back(segment);
        owners.push_back(Access::State(fine).DistributionMap()[index]);
        source_box_index.push_back(index);
      }
    }
    if (!source_box_index.empty()) {
      route.buffer = std::make_unique<DistributionFab>(
          BoxArray(route_boxes), DistributionMapping(owners), 1, 0);
      bind_route_source(route, source_box_index, Access::State(fine));
    }

    BoxList incoming_boxes;
    Vector<int> incoming_owners;
    std::vector<int> incoming_source_box_index;
    auto& incoming_route = m_fine_incoming_routes[q];
    for (int index = 0; index < shell_boxes.size(); ++index) {
      Box shifted = shell_boxes[index];
      shifted.shift(shift);
      auto intersections = fine_boxes.intersections(shifted);
      std::sort(intersections.begin(), intersections.end(),
                [](auto const& left, auto const& right) {
                  return left.first < right.first;
                });
      for (auto const& intersection : intersections) {
        incoming_boxes.push_back(intersection.second);
        incoming_owners.push_back(shell_mapping[index]);
        incoming_source_box_index.push_back(index);
      }
    }
    if (!incoming_source_box_index.empty()) {
      incoming_route.buffer = std::make_unique<DistributionFab>(
          BoxArray(incoming_boxes), DistributionMapping(incoming_owners), 1, 0);
      bind_route_source(incoming_route, incoming_source_box_index,
                        m_coarse_shell);
    }
  }
}

} // namespace lbm3d
