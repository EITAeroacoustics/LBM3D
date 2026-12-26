#include "PreprocessGrid.H"
#include "CapacityLimits.H"
#include "MemoryInputBuffer.H"

#include <RefinementBoxLimits.H>

#include <AMReX.H>
#include <AMReX_BoxList.H>
#include <AMReX_Print.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <istream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace lbm3d::preprocess {
namespace {

std::vector<amrex::BoxArray> ReadSparseLayout(std::string const& path,
                                              int n_levels, int eb_subdivisions,
                                              amrex::Box const& base_domain) {
  std::vector<amrex::Vector<amrex::Box>> listed;
  {
    amrex::Vector<char> buffer;
    amrex::ParallelDescriptor::ReadAndBcastFile(path, buffer);
    lbm3d::case_io::MemoryInputBuffer input_buffer(buffer.data(),
                                                   buffer.size() - 1);
    std::istream input(&input_buffer);
    std::string magic;
    int level_count = 0;
    amrex::Long box_count = 0;
    input >> magic >> level_count >> box_count;
    if (n_levels == 0)
      n_levels = level_count;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !input.fail() && magic == "LBM3D_REFINEMENT_LAYOUT_V1" &&
            level_count == n_levels && n_levels >= 2 && n_levels <= 17 &&
            box_count >= n_levels &&
            box_count <=
                amrex::Long(n_levels) * std::numeric_limits<int>::max(),
        ("Sparse layout " + path +
         " must declare the configured level count and boxes.")
            .c_str());
    if (eb_subdivisions)
      CheckedEbScale(base_domain, n_levels - 1, eb_subdivisions);
    listed.resize(n_levels);
    // The file counts all levels, but each level uses int box indices.
    for (amrex::Long index = 0; index < box_count; ++index) {
      int level = -1;
      int lo[3]{};
      int hi[3]{};
      input >> level >> lo[0] >> lo[1] >> lo[2] >> hi[0] >> hi[1] >> hi[2];
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          !input.fail() && level >= 0 && level < n_levels && lo[0] >= 0 &&
              lo[1] >= 0 && lo[2] >= 0 && lo[0] < hi[0] && lo[1] < hi[1] &&
              lo[2] < hi[2],
          ("Sparse layout " + path + " record " + std::to_string(index + 1) +
           " has an invalid half-open box.")
              .c_str());
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          listed[level].size() < std::numeric_limits<int>::max(),
          "Sparse layout exceeds the per-level box index range.");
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
          grid::CanRefineByTwo(domain),
          "Sparse level domain exceeds AMReX index or point-count range.");
      domain.refine(2);
    }
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      levels.front().numPts() == base_domain.numPts(),
      "Sparse layout level 0 boxes must cover the complete base domain.");
  return levels;
}

} // namespace

InitialGrid InitialGrid::Build(int levels, int eb_subdivisions,
                               std::string const& layout_file) {
  InitialGrid base;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(base.maxLevel() == 0,
                                   "Case packages support amr.max_level=0.");
  auto const domain = base.Geom(0).Domain();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      grid::CanRefine(domain, 1),
      "Base grid exceeds AMReX index or point-count range.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      MacroFieldFits(domain.numPts()),
      "Level 0 InitialMacros exceeds MPI byte offset range.");
  bool const require_rectangle = eb_subdivisions == 0;
  if (layout_file.empty()) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        MinimumBoxesFit(domain, base.effectiveMaxGridSize(0)),
        "Automatic base grid exceeds the per-level box index range.");
    if (eb_subdivisions)
      CheckedEbScale(domain, levels - 1, eb_subdivisions);
  }
  if (levels == 1 && layout_file.empty()) {
    base.MakeNewGrids(0.);
    return base;
  }
  // Check all index ranges before AmrMesh constructs the refined geometries.
  auto inputs =
      layout_file.empty()
          ? ReadRegions(domain, levels, require_rectangle,
                        base.effectiveMaxGridSize(0))
          : ReadSparseLayout(layout_file, levels, eb_subdivisions, domain);
  if (!layout_file.empty())
    levels = static_cast<int>(inputs.size());
  amrex::AmrInfo info;
  info.max_level = levels - 1;
  info.ref_ratio.assign(levels, amrex::IntVect(2));
  info.n_error_buf.assign(levels, amrex::IntVect(0));
  info.n_proper = 2;
  info.grid_eff = 1.;
  info.refine_grid_layout = false;
  info.refine_grid_layout_dims = amrex::IntVect(0);
  info.max_grid_size.assign(levels, base.effectiveMaxGridSize(0));
  info.blocking_factor.assign(levels, base.blockingFactor(0));
  InitialGrid mesh(base.Geom(0), info);
  if (!layout_file.empty()) {
    for (int level = 0; level < levels; ++level)
      mesh.Install(level, inputs[level]);
  } else if (require_rectangle) {
    // Dense refinement must not expand a thin or unaligned rectangle during
    // clustering.
    base.MakeNewGrids(0.);
    mesh.SetBoxArray(0, base.boxArray(0));
    mesh.SetDistributionMap(0, base.DistributionMap(0));
    auto limit = base.effectiveMaxGridSize(0);
    for (int d = 0; d < 3; ++d)
      limit[d] = std::max(1, limit[d] / 2);
    for (int level = 1; level < levels; ++level) {
      auto& boxes = inputs[level - 1];
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          MinimumBoxesFit(boxes[0], limit),
          "Dense refinement exceeds the per-level box index range.");
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          MacroFieldFits(8 * boxes.numPts()),
          "Refined InitialMacros exceeds MPI byte offset range.");
      boxes.maxSize(limit);
      boxes.refine(2);
      mesh.Install(level, boxes);
    }
  } else {
    mesh.GenerateTagged(std::move(inputs));
    return mesh;
  }
  mesh.SetFinestLevel(levels - 1);
  return mesh;
}

void InitialGrid::Install(int level, amrex::BoxArray const& boxes) {
  amrex::DistributionMapping const mapping(boxes);
  SetBoxArray(level, boxes);
  SetDistributionMap(level, mapping);
}

// Only package validation and writing need the projected bounds.
std::vector<RefinedLevelInput> InitialGrid::FineLevels() const {
  std::vector<RefinedLevelInput> result;
  result.reserve(finestLevel());
  for (int level = 1; level <= finestLevel(); ++level) {
    auto const& boxes = boxArray(level);
    result.push_back(
        {amrex::coarsen(boxes, 2).minimalBox(), boxes, DistributionMap(level)});
  }
  return result;
}

bool InitialGrid::RetainBlocks(int index, std::span<unsigned char const> keep,
                               amrex::Long removed) {
  AMREX_ALWAYS_ASSERT(index > 0 && index <= finestLevel());
  auto const& boxes = boxArray(index);
  AMREX_ALWAYS_ASSERT(keep.size() == static_cast<std::size_t>(boxes.size()));
  auto const count = boxes.size() - removed;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      count > 0, "Solid coarsening cannot remove an entire level.");
  amrex::Long cells = 0;
  if (removed) {
    amrex::BoxList selected;
    selected.reserve(count);
    for (int i = 0; i < boxes.size(); ++i) {
      if (keep[i])
        selected.push_back(boxes[i]);
      else
        cells += boxes[i].numPts();
    }
    amrex::BoxArray const retained(std::move(selected));
    Install(index, retained);
  }
  amrex::Print() << "SOLID_COARSEN level=" << index
                 << " original_blocks=" << count + removed
                 << " retained_blocks=" << count
                 << " removed_blocks=" << removed << " removed_cells=" << cells
                 << "\n";
  return removed != 0;
}

} // namespace lbm3d::preprocess
