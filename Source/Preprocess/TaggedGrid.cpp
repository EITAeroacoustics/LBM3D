#include "PreprocessGrid.H"
#include <RefinementBoxLimits.H>
#include <AMReX_TagBox.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <utility>
#include <fstream>
#include <filesystem>

namespace lbm3d::preprocess {
void InitialGrid::ErrorEst(int level, amrex::TagBoxArray& tags, amrex::Real,
                           int) {
  tags.setVal(m_regions.at(level), amrex::TagBox::SET);
}

void InitialGrid::GenerateTagged(std::vector<amrex::BoxArray> regions) {
  m_regions = std::move(regions);
  MakeNewGrids(0.);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      finestLevel() == maxLevel(),
      "Tagged regions did not generate all requested levels.");
  for (int lev = 1; lev <= finestLevel(); ++lev) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        boxArray(lev).contains(amrex::refine(m_regions[lev - 1], 2), true),
        "Generated grids do not cover tagged region.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        grid::HasParentGuard(boxArray(lev - 1),
                             amrex::coarsen(boxArray(lev), 2)),
        "Tagged grid lacks two parent guard cells.");
  }
  m_regions.clear();
  for (int lev = 0; lev <= finestLevel(); ++lev) {
    auto const& ba = boxArray(lev);
    amrex::Print() << "TAGGED level=" << lev << " boxes=" << ba.size()
                   << " cells=" << ba.numPts() << "\n";
  }
}

std::vector<amrex::BoxArray> ReadRegions(amrex::Box domain, int levels,
                                         bool require_rectangle) {
  std::vector<amrex::BoxArray> regions;
  for (int level = 1; level < levels; ++level) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        grid::CanRefineByTwo(domain),
        "Refined grid exceeds index or cell count range.");
    amrex::ParmParse pp("refinement.level" + std::to_string(level));
    amrex::Vector<int> indices;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        pp.queryarr("parent_boxes", indices) && !indices.empty() &&
            indices.size() % 6 == 0 &&
            (!require_rectangle || indices.size() == 6),
        "Each level requires parent_boxes in groups of six indices, exactly "
        "one group without STL.");
    amrex::BoxList boxes;
    for (int i = 0; i < indices.size(); i += 6) {
      amrex::Box box(amrex::IntVect(indices.data() + i),
                     amrex::IntVect(indices.data() + i + 3));
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          box.ok() && domain.contains(box),
          "Invalid refinement box in parent domain.");
      boxes.push_back(box);
    }
    amrex::BoxArray requested(std::move(boxes));
    if (requested.size() > 1)
      requested.removeOverlap();
    auto const parents =
        level == 1 ? amrex::BoxArray(domain) : amrex::refine(regions.back(), 2);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        grid::HasParentGuard(parents, requested),
        ("Refinement level " + std::to_string(level) +
         " needs two parent cells inside the previous region union.")
            .c_str());
    amrex::Print() << "REGIONS level=" << level
                   << " requested_cells=" << 8 * requested.numPts() << "\n";
    regions.push_back(std::move(requested));
    domain.refine(2);
  }
  return regions;
}
void WriteLayout(std::string const& path, amrex::AmrMesh const& mesh) {
  if (amrex::ParallelDescriptor::IOProcessor() && !path.empty()) {
    int const levels = mesh.finestLevel() + 1;
    amrex::Long count = 0;
    for (int lev = 0; lev < levels; ++lev)
      count += mesh.boxArray(lev).size();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!std::filesystem::exists(path),
                                     "Tagged layout output already exists.");
    std::ofstream out(path);
    out << "LBM3D_REFINEMENT_LAYOUT_V1\n" << levels << " " << count << "\n";
    for (int lev = 0; lev < levels; ++lev) {
      auto const& boxes = mesh.boxArray(lev);
      for (int i = 0; i < boxes.size(); ++i) {
        auto box = boxes[i];
        out << lev;
        for (int d = 0; d < 3; ++d)
          out << " " << box.smallEnd(d);
        for (int d = 0; d < 3; ++d)
          out << " " << box.bigEnd(d) + 1;
        out << "\n";
      }
    }
    out.close();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(out.good(),
                                     "Cannot finish tagged layout output.");
  }
}
} // namespace lbm3d::preprocess
