#include "PreprocessGrid.H"
#include "CapacityLimits.H"
#include <ArchiveCollectives.H>
#include <RefinementBoxLimits.H>
#include <StagedTextFile.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_TagBox.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_RealBox.H>
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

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
  if (!amrex::ParallelDescriptor::IOProcessor())
    return;
  for (int lev = 0; lev <= finestLevel(); ++lev) {
    auto const& ba = boxArray(lev);
    amrex::Print() << "TAGGED level=" << lev << " boxes=" << ba.size()
                   << " cells=" << ba.numPts() << "\n";
  }
}

namespace {
// Named physical bounds are half-open. Snap near-integer coordinates before
// rounding outwards, and convert the high end to AMReX's inclusive index.
amrex::Box ProjectRegion(amrex::Geometry const& base, amrex::Box const& domain,
                         std::string const& name) {
  auto const prefix = "refinement." + name;
  amrex::ParmParse pp(prefix);
  amrex::Vector<amrex::Real> lo, hi;
  pp.getarr("lower_corner", lo);
  pp.getarr("upper_corner", hi);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(lo.size() == 3 && hi.size() == 3,
                                   prefix + " requires two 3D corners.");
  amrex::RealBox const region(lo.data(), hi.data());
  amrex::IntVect lower, upper;
  for (int d = 0; d < 3; ++d) {
    double const a = base.ProbLo(d), b = base.ProbHi(d);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::isfinite(b - a) && a <= region.lo(d) &&
            region.lo(d) < region.hi(d) && region.hi(d) <= b,
        prefix + " invalid region bounds on " + std::string(1, "xyz"[d]));
    int const count = domain.length(d);
    auto index = [&](double x) {
      double const t = ((x - a) / (b - a)) * count;
      double const nearest = std::round(t);
      return std::abs(t - nearest) <=
                     16 * std::numeric_limits<double>::epsilon() *
                         std::max(1., std::abs(t))
                 ? nearest
                 : t;
    };
    int const first = static_cast<int>(std::floor(index(region.lo(d))));
    int const end = static_cast<int>(std::ceil(index(region.hi(d))));
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        end > first, prefix + " region is below coordinate resolution");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        first >= 2 && end <= count - 2,
        prefix + " need two parent cells inside domain on " +
            std::string(1, "xyz"[d]));
    lower[d] = domain.smallEnd(d) + first;
    upper[d] = domain.smallEnd(d) + (end - 1);
  }
  return amrex::Box(lower, upper);
}
} // namespace

std::vector<amrex::BoxArray> ReadRegions(amrex::Geometry const& base,
                                         int levels, bool require_rectangle,
                                         amrex::IntVect const& max_size) {
  std::vector<amrex::BoxArray> regions;
  auto domain = base.Domain();
  for (int level = 1; level < levels; ++level) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        grid::CanRefineByTwo(domain),
        "Refined grid exceeds index or cell count range.");
    amrex::ParmParse pp("refinement.level" + std::to_string(level));
    amrex::BoxList boxes;
    auto append = [&](amrex::Box const& box) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          box.ok() && domain.contains(box),
          "Invalid refinement box in parent domain.");
      if (!require_rectangle) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            MinimumBoxesFit(amrex::refine(box, 2), max_size),
            "Tagged rectangle exceeds the per-level box index range.");
      }
      boxes.push_back(box);
    };
    amrex::Vector<std::string> names;
    if (pp.queryarr("region_names", names)) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          !pp.contains("parent_boxes") && !names.empty() &&
              (!require_rectangle || names.size() == 1),
          "Expected named regions only, exactly one without STL.");
      for (auto const& name : names)
        append(ProjectRegion(base, domain, name));
    } else {
      // Direct AMReX contract fixtures already supply inclusive parent indices.
      amrex::Vector<int> indices;
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          pp.queryarr("parent_boxes", indices) && !indices.empty() &&
              indices.size() % 6 == 0 &&
              (!require_rectangle || indices.size() == 6),
          "Each level requires parent_boxes in groups of six indices, exactly "
          "one group without STL.");
      for (amrex::Long i = 0; i < indices.size(); i += 6)
        append(amrex::Box(amrex::IntVect(indices.data() + i),
                          amrex::IntVect(indices.data() + i + 3)));
    }
    amrex::BoxArray requested(std::move(boxes));
    if (requested.size() > 1)
      requested.removeOverlap();
    auto const requested_cells = 8 * requested.numPts();
    if (!require_rectangle) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          UnionVolumeFits(requested_cells, max_size),
          "Tagged union exceeds the per-level box index range.");
    }
    auto const parents =
        level == 1 ? amrex::BoxArray(domain) : amrex::refine(regions.back(), 2);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        grid::HasParentGuard(parents, requested),
        ("Refinement level " + std::to_string(level) +
         " needs two parent cells inside the previous region union.")
            .c_str());
    amrex::Print() << "REGIONS level=" << level
                   << " requested_cells=" << requested_cells << "\n";
    regions.push_back(std::move(requested));
    domain.refine(2);
  }
  return regions;
}

void WriteLayout(std::string const& path, amrex::AmrMesh const& mesh) {
  if (path.empty())
    return;
  auto publish = [&] {
    StagedTextFile file;
    if (!file.Create(path + ".partial"))
      return false;
    auto& out = file.Stream();
    int const levels = mesh.finestLevel() + 1;
    amrex::Long count = 0;
    for (int lev = 0; lev < levels; ++lev)
      count += mesh.boxArray(lev).size();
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
    // Only publish layouts that the AMReX text reader can broadcast.
    auto const bytes = file.FlushAndCheck();
    if (bytes < 0)
      return false;
    if (!case_io::FitsBroadcastText(bytes)) {
      amrex::Print() << "Layout exceeds AMReX broadcast limit: " << path
                     << '\n';
      return false;
    }
    return file.Finish(path);
  };
  // No rank may start a package if another job claimed the layout name.
  namespace mpi = amrex::ParallelDescriptor;
  int published = mpi::IOProcessor() && publish();
  mpi::Bcast(&published, 1, mpi::IOProcessorNumber());
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      published, "Cannot create or publish refinement.layout_output: " + path +
                     ". Check the destination and its .partial file.");
}
} // namespace lbm3d::preprocess
