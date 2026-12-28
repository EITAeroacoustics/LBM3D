#include "EbCodecCheck.H"
#include "EbTestRuntime.H"
#include "EbAudit.H"
#include <EbPackage.H>
#include <OwnedRecordIndex.H>
#include <SurfelPackage.H>
#include <SurfaceSupportArchive.H>
#include <AMReX.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_ParallelDescriptor.H>

namespace {
void CheckLocalRecords(amrex::BoxArray const& boxes,
                       amrex::DistributionMapping const& mapping) {
  using namespace lbm3d::case_io;
  struct Row {
    int box_id;
  };
  std::vector<Row> rows;
  for (int id = boxes.size(); id-- > 0;)
    if (mapping[id] == amrex::ParallelDescriptor::MyProc())
      rows.push_back({id});
  OwnedRecordIndex reversed(boxes, mapping, rows);
  for (std::size_t i = 0; i < rows.size(); ++i)
    AMREX_ALWAYS_ASSERT(reversed[rows[i].box_id] == i);
  if (!rows.empty()) {
    auto const last = rows.back();
    rows.pop_back();
    OwnedRecordIndex incomplete(boxes, mapping, rows);
    AMREX_ALWAYS_ASSERT(incomplete[last.box_id] == rows.size());
    rows.push_back(last);
    rows.push_back(last);
    try {
      OwnedRecordIndex duplicate(boxes, mapping, rows, InvalidRecord::Throw);
      amrex::Abort("Accepted duplicate block ID");
    } catch (std::out_of_range const&) {
    }
  }
}
} // namespace

int main(int argc, char** argv) {
  return lbm3d::tests::RunEbTest(argc, argv, [] {
    using namespace lbm3d;
    namespace mpi = amrex::ParallelDescriptor;
    std::string directory;
    amrex::ParmParse("package").get("path", directory);
    auto const package = ReadCasePackage(directory);
    int const level = package.surfel_level;
    auto const& boxes = LevelBoxes(package, level);
    auto const geometry = LevelGeometry(package, level);
    amrex::DistributionMapping mapping(boxes);
    // Check the recovered FP64 facet geometry against the identity stored
    // with the native stencils. Keep this extra I/O out of scale benchmarks.
    bool check_surface = false;
    amrex::ParmParse("test").query("check_surface", check_surface);
    if (check_surface) {
      CheckLocalRecords(boxes, mapping);
      AMREX_ALWAYS_ASSERT(package.has_native_support);
      auto const facets =
          ReadRefinedSurfelFacetBoxes(directory, package, mapping);
      auto const tables = case_io::ReadSurfaceSupport(
          directory, level, geometry, boxes, mapping, facets);
      AMREX_ALWAYS_ASSERT(tables.size() == facets.size());
      amrex::Long count = 0;
      for (auto const& block : facets)
        count += block.facets.size();
      mpi::ReduceLongSum(count);
      AMREX_ALWAYS_ASSERT(count > 0);
      amrex::Print() << "V24_SURFACE_OK facets=" << count << '\n';
    }
    auto const blocks = ReadEbBlocks(directory, package, mapping);
    if (check_surface)
      lbm3d::tests::CheckEbCodec(directory, blocks, level,
                                 package.eb_subdivisions, geometry, boxes,
                                 mapping);
    auto const fluid =
        ReadRefinedFluidBoxes(directory, package, level, mapping);
    preprocess::AuditEbTransport(boxes, mapping, geometry, fluid, blocks);
    amrex::Long sources = 0, boundaries = 0, multiple = 0;
    double area = 0., volume = 0., max_repeat_fraction = 0.;
    for (auto const& block : blocks) {
      sources += block.sources.size();
      boundaries += block.boundaries.size();
      for (auto const& b : block.boundaries)
        area += b.area;
      for (auto const& source : block.sources)
        for (auto const& dir : source.directions)
          for (auto const& route : dir.routes)
            if (route.reflections > 1) {
              ++multiple;
              max_repeat_fraction =
                  std::max(max_repeat_fraction,
                           route.departure.volume / source.fluid.volume);
            }
    }
    for (int l = 0; l <= level; ++l) {
      auto const& grid = LevelBoxes(package, l);
      auto const dx = LevelGeometry(package, l).CellSize(0);
      auto const integrate = [&](auto const& data) {
        for (auto const& block : data)
          for (auto const& f : block.fluid_cells)
            volume += dx * dx * dx - f.volume;
      };
      if (l == level)
        integrate(fluid);
      else
        integrate(ReadRefinedFluidBoxes(directory, package, l,
                                        amrex::DistributionMapping(grid)));
    }
    mpi::ReduceLongSum(sources);
    mpi::ReduceLongSum(boundaries);
    mpi::ReduceLongSum(multiple);
    mpi::ReduceRealMax(max_repeat_fraction);
    mpi::ReduceRealSum(area);
    mpi::ReduceRealSum(volume);
    AMREX_ALWAYS_ASSERT(sources > 0 && volume > 0.);
    amrex::Print() << "V24 n=" << package.eb_subdivisions
                   << " sources=" << sources << " boundaries=" << boundaries
                   << " multiple=" << multiple << " area=" << area
                   << " max_repeat=" << max_repeat_fraction
                   << " volume=" << volume
                   << " static=" << package.FilesFor(directory).StaticIdentity()
                   << "\n";
  });
}
