#include "EbCodecCheck.H"
#include "EbTestRuntime.H"
#include "EbAudit.H"
#include <CasePackageWriter.H>
#include <EbPackage.H>
#include <filesystem>
#include <OwnedRecordIndex.H>
#include <SurfelPackage.H>
#include <SurfaceSupportArchive.H>
#include <AMReX.H>
#include <AMReX_BoxList.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_ParallelDescriptor.H>

namespace {
// Publish valid, disjoint SDK regions with exactly one routed source
// uncovered. Only its owner can detect the gap when binding named loads.
std::vector<lbm3d::BodyRegion> BodyGap(std::string const& directory,
                                       lbm3d::LoadedCasePackage const& src) {
  using namespace lbm3d;
  AMREX_ALWAYS_ASSERT(amrex::ParallelDescriptor::NProcs() == 1);
  auto const& boxes = LevelBoxes(src, src.surfel_level);
  auto const domain = LevelGeometry(src, src.surfel_level).Domain();
  auto const blocks =
      ReadEbBlocks(directory, src, amrex::DistributionMapping(boxes));
  std::vector<BodyRegion> bodies;
  for (auto block = blocks.rbegin(); block != blocks.rend(); ++block)
    for (auto const& source : block->sources)
      for (auto const& dir : source.directions)
        if (!dir.routes.empty()) {
          amrex::IntVect const cell(source.source);
          for (auto const& piece : amrex::boxDiff(domain, {cell, cell}))
            bodies.push_back({"body" + std::to_string(bodies.size()), piece});
          return bodies;
        }
  amrex::Abort("Missing routed source for body gap test");
  return {};
}

// Exercise the public transport callback with an independently supplied set
// of records. The source is a small, previously verified, sponge-free case.
void Republish(std::string const& directory,
               lbm3d::LoadedCasePackage const& src,
               std::filesystem::path const& transport) {
  using namespace lbm3d;
  namespace fs = std::filesystem;
  std::vector<RefinedLevelInput> levels;
  for (auto const& level : src.refined_levels)
    levels.push_back({level.coarse_region, level.boxes,
                      amrex::DistributionMapping(level.boxes)});
  bool gap = false;
  amrex::ParmParse("test").query("body_gap", gap);
  WriteRefinedCasePackage(
      transport.string() + ".out", CaseGeometry(src), src.boxes,
      amrex::DistributionMapping(src.boxes), levels,
      [&](int l, amrex::MultiFab& field, auto const&) {
        ReadLevelInitialMacros(directory, l, field);
      },
      src.boundary, src.uniform_body_force, src.blocking_factor,
      src.max_grid_size,
      [&](int l, auto const&, auto const& dm, auto const&, auto const*) {
        auto rows = ReadRefinedFluidBoxes(directory, src, l, dm);
        if (l == src.surfel_level) {
          auto facets = ReadRefinedSurfelFacetBoxes(directory, src, dm);
          AMREX_ALWAYS_ASSERT(rows.size() == facets.size());
          for (std::size_t i = 0; i < rows.size(); ++i) {
            AMREX_ALWAYS_ASSERT(rows[i].box_id == facets[i].box_id);
            rows[i].facets = std::move(facets[i].facets);
          }
        }
        return rows;
      },
      true,
      [&](int, std::string const& output, auto const&, auto const&,
          auto const&) {
        if (amrex::ParallelDescriptor::IOProcessor())
          for (auto const& item : fs::directory_iterator(transport))
            fs::copy(item.path(), fs::path(output) / item.path().filename(),
                     fs::copy_options::recursive);
      },
      1, {}, src.eb_subdivisions, gap ? BodyGap(directory, src) : src.bodies);
}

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
    std::string transport;
    if (amrex::ParmParse("test").query("transport", transport)) {
      Republish(directory, package, transport);
      return;
    }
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
      amrex::Print() << "V25_SURFACE_OK facets=" << count << '\n';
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
    amrex::Print() << "V25 n=" << package.eb_subdivisions
                   << " sources=" << sources << " boundaries=" << boundaries
                   << " multiple=" << multiple << " area=" << area
                   << " max_repeat=" << max_repeat_fraction
                   << " volume=" << volume
                   << " static=" << package.FilesFor(directory).StaticIdentity()
                   << "\n";
  });
}
