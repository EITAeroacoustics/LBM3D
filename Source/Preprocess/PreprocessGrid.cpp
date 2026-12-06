#include "PreprocessGrid.H"

#include "MemoryInputBuffer.H"

#include <AMReX.H>
#include <AMReX_BoxList.H>
#include <AMReX_ParmParse.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cstdint>
#include <istream>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace lbm3d::preprocess {
namespace {

bool CanRefineByTwo(amrex::Box const& box) {
  if (!box.ok()) {
    return false;
  }
  std::uint64_t volume = 1;
  auto const max_points =
      static_cast<std::uint64_t>(std::numeric_limits<amrex::Long>::max());
  for (int d = 0; d < 3; ++d) {
    std::int64_t const lo = 2 * static_cast<std::int64_t>(box.smallEnd(d));
    std::int64_t const hi = 2 * static_cast<std::int64_t>(box.bigEnd(d)) + 1;
    if (lo < std::numeric_limits<int>::min() ||
        lo > std::numeric_limits<int>::max() ||
        hi < std::numeric_limits<int>::min() ||
        hi > std::numeric_limits<int>::max()) {
      return false;
    }
    auto const extent = static_cast<std::uint64_t>(hi - lo + 1);
    if (volume > max_points / extent) {
      return false;
    }
    volume *= extent;
  }
  return true;
}

bool SameBoxes(amrex::BoxArray const& left, amrex::BoxArray const& right) {
  if (left.size() != right.size()) {
    return false;
  }
  std::vector<int> first(left.size());
  std::vector<int> second(right.size());
  std::iota(first.begin(), first.end(), 0);
  std::iota(second.begin(), second.end(), 0);
  auto less = [](amrex::Box const& a, amrex::Box const& b) {
    for (int d = 0; d < 3; ++d) {
      if (a.smallEnd(d) != b.smallEnd(d)) {
        return a.smallEnd(d) < b.smallEnd(d);
      }
      if (a.bigEnd(d) != b.bigEnd(d)) {
        return a.bigEnd(d) < b.bigEnd(d);
      }
    }
    return false;
  };
  std::sort(first.begin(), first.end(),
            [&](int a, int b) { return less(left[a], left[b]); });
  std::sort(second.begin(), second.end(),
            [&](int a, int b) { return less(right[a], right[b]); });
  for (std::size_t index = 0; index < first.size(); ++index) {
    if (left[first[index]] != right[second[index]]) {
      return false;
    }
  }
  return true;
}

std::vector<amrex::BoxArray> ReadSparseLayout(std::string const& path,
                                              int n_levels,
                                              amrex::BoxArray const& base_boxes,
                                              amrex::Box const& base_domain) {
  std::vector<amrex::Vector<amrex::Box>> listed(n_levels);
  {
    amrex::Vector<char> buffer;
    amrex::ParallelDescriptor::ReadAndBcastFile(path, buffer);
    lbm3d::case_io::MemoryInputBuffer input_buffer(buffer.data(),
                                                   buffer.size() - 1);
    std::istream input(&input_buffer);
    std::string magic;
    int level_count = 0;
    int box_count = 0;
    input >> magic >> level_count >> box_count;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        magic == "LBM3D_REFINEMENT_LAYOUT_V1" && level_count == n_levels &&
            box_count > 0,
        "Sparse layout must declare the configured level count and boxes.");
    for (int index = 0; index < box_count; ++index) {
      int level = -1;
      int lo[3]{};
      int hi[3]{};
      input >> level >> lo[0] >> lo[1] >> lo[2] >> hi[0] >> hi[1] >> hi[2];
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          !input.fail() && level >= 0 && level < n_levels && lo[0] < hi[0] &&
              lo[1] < hi[1] && lo[2] < hi[2],
          "Sparse layout has an invalid half-open box record.");
      listed[level].emplace_back(
          amrex::IntVect(AMREX_D_DECL(lo[0], lo[1], lo[2])),
          amrex::IntVect(AMREX_D_DECL(hi[0] - 1, hi[1] - 1, hi[2] - 1)));
    }
    std::string trailing;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !(input >> trailing),
        "Sparse layout contains more boxes than its declared count.");
  }
  std::vector<amrex::BoxArray> levels;
  levels.reserve(n_levels);
  amrex::Box domain = base_domain;
  for (int level = 0; level < n_levels; ++level) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!listed[level].empty(),
                                     "Sparse layout has an empty level.");
    amrex::BoxArray boxes{amrex::BoxList(std::move(listed[level]))};
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        boxes.isDisjoint() && domain.contains(boxes.minimalBox()),
        "Sparse layout boxes must be disjoint and inside their level domain.");
    levels.push_back(std::move(boxes));
    if (level + 1 < n_levels) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          CanRefineByTwo(domain),
          "Sparse level domain exceeds AMReX index or point-count range.");
      domain.refine(2);
    }
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      SameBoxes(levels.front(), base_boxes),
      "Sparse layout level 0 boxes must match the AMReX base grid; set "
      "amr.max_grid_size to the layout's level-0 box size.");
  return levels;
}

} // namespace

std::vector<RefinedLevelInput>
BuildRefinedLevels(InitialGrid const& grid, int n_levels, bool sparse_layout,
                   std::string const& layout_file) {
  std::vector<RefinedLevelInput> refined_levels;
  refined_levels.reserve(n_levels - 1);
  if (sparse_layout) {
    auto layouts = ReadSparseLayout(layout_file, n_levels, grid.Boxes(),
                                    grid.Geom(0).Domain());
    for (int level = 1; level < n_levels; ++level) {
      amrex::BoxArray fine_boxes = std::move(layouts[level]);
      amrex::Box const coarse_region =
          amrex::coarsen(fine_boxes, 2).minimalBox();
      amrex::DistributionMapping fine_mapping(fine_boxes);
      refined_levels.push_back(
          {coarse_region, std::move(fine_boxes), std::move(fine_mapping)});
    }
  } else {
    amrex::Box parent_region = grid.Geom(0).Domain();
    amrex::Box level_domain = parent_region;
    for (int level = 1; level < n_levels; ++level) {
      amrex::ParmParse level_pp("refinement.level" + std::to_string(level));
      amrex::Vector<int> coarse_lo;
      amrex::Vector<int> coarse_hi;
      bool const has_lo = level_pp.queryarr("coarse_lo", coarse_lo);
      bool const has_hi = level_pp.queryarr("coarse_hi", coarse_hi);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          has_lo && has_hi && coarse_lo.size() == 3 && coarse_hi.size() == 3,
          "Each refinement.levelN requires three coarse_lo and "
          "coarse_hi indices in its parent level.");
      amrex::Box coarse_region(amrex::IntVect(AMREX_D_DECL(
                                   coarse_lo[0], coarse_lo[1], coarse_lo[2])),
                               amrex::IntVect(AMREX_D_DECL(
                                   coarse_hi[0], coarse_hi[1], coarse_hi[2])));
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          coarse_region.ok() && CanRefineByTwo(coarse_region) &&
              amrex::grow(parent_region, -2).contains(coarse_region),
          "Each refined region must fit integer index and point-count "
          "ranges and stay two parent cells inside its parent coverage.");
      amrex::IntVect coarse_max = grid.effectiveMaxGridSize(0);
      for (int d = 0; d < 3; ++d) {
        coarse_max[d] = std::max(1, coarse_max[d] / 2);
      }
      amrex::BoxArray fine_boxes(coarse_region);
      fine_boxes.maxSize(coarse_max);
      fine_boxes.refine(2);
      amrex::DistributionMapping fine_mapping(fine_boxes);
      refined_levels.push_back(
          {coarse_region, std::move(fine_boxes), std::move(fine_mapping)});
      parent_region = amrex::refine(coarse_region, 2);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          CanRefineByTwo(level_domain),
          "Refined level geometry exceeds AMReX index or point-count "
          "range.");
      level_domain.refine(2);
    }
  }
  return refined_levels;
}

} // namespace lbm3d::preprocess
