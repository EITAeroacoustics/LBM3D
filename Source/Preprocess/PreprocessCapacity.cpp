#include "PreprocessCapacity.H"
#include "CapacityLimits.H"
#include "EbGeometry.H"
#include "EbSamplePlan.H"
#include <GeneratedPackage.H>
#include <InputSession.H>
#include <OwnedBoxes.H>
#include <SpongeData.H>

#include <AMReX_AmrMesh.H>
#include <AMReX_FabArrayBase.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <sstream>
#include <vector>

namespace lbm3d::preprocess {
namespace {
namespace pd = amrex::ParallelDescriptor;
using amrex::Long;

// The tail records the sparse sponge and simultaneous field words. The
// separate archives fit MPI_Offset, so even a single-level overlap of
// four macro components and one sponge fits Long when measured in words.
struct LocalFields {
  explicit LocalFields(int levels) : values(2 * levels + 2) {}
  Long& Boxes(int level) { return values[2 * level]; }
  Long& Cells(int level) { return values[2 * level + 1]; }
  Long& Sponge() { return values[values.size() - 2]; }
  Long& Peak() { return values.back(); }

  void SetPeak(int levels) {
    Peak() = Sponge();
    if (levels == 1)
      Peak() += 4 * Cells(0);
    else
      for (int l = 0; l < levels; ++l)
        Peak() = std::max(Peak(), 4 * Cells(l));
  }

  void Max() { pd::ReduceLongMax(values.data(), int(values.size())); }
  std::vector<Long> values;
};

struct BaseCounts {
  Long local_boxes = 0, local_cells = 0;
  Long local_sponge = 0, sponge_cells = 0, patches = 0;
};

BaseCounts CountBaseFields(amrex::AmrMesh const& mesh,
                           SpongeDefinition const& sponge, bool report) {
  auto const& boxes = mesh.boxArray(0);
  constexpr Long max_patches = std::numeric_limits<int>::max();
  // Two boundary slabs per axis split a box into at most 3^3 regions.
  // Skip the extra pass in ordinary writes when overflow is impossible.
  if (!report && (sponge.regions.empty() || boxes.size() <= max_patches / 27))
    return {};
  BaseCounts result;
  auto count_patch = [&](amrex::Box const& patch) {
    result.local_sponge += patch.numPts();
    ++result.patches;
  };
  amrex::FabArrayBase const local(boxes, mesh.DistributionMap(0), 1, 0);
  grid::ForEachOwnedBox(local, [&](int id) {
    auto const& parent = boxes[id];
    if (report) {
      ++result.local_boxes;
      result.local_cells += parent.numPts();
    }
    if (!sponge.regions.empty())
      sponge_detail::ForEachSpongePatch(parent, sponge, count_patch);
  });
  if (sponge.regions.empty())
    return result;
  result.sponge_cells = result.local_sponge;
  pd::ReduceLongSum({result.sponge_cells, result.patches});
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      result.patches <= max_patches,
      "Sparse sponge exceeds the per-field patch index range.");
  return result;
}

// A total spanning several independent files is only informational. Never
// use a wrapped value or impose a single-file offset limit on the package.
std::optional<std::uint64_t> TotalBytes(Long cells, std::uint64_t extra) {
  if (std::uint64_t(cells) >
      (std::numeric_limits<std::uint64_t>::max() - extra) / MacroCellBytes)
    return std::nullopt;
  return cells * MacroCellBytes + extra;
}

std::string Format(std::optional<std::uint64_t> bytes) {
  return bytes ? std::to_string(*bytes) : "overflow";
}

void ReportSpace(input::InputSession const& session,
                 std::filesystem::path directory,
                 std::optional<std::uint64_t> lower) {
  namespace fs = std::filesystem;
  std::error_code error;
  auto parent = directory.parent_path();
  while (!parent.empty() && !fs::exists(parent, error) && !error &&
         parent != parent.parent_path())
    parent = parent.parent_path();
  if (parent.empty())
    parent = ".";
  auto const bytes = fs::space(parent, error).available;
  std::ostringstream out;
  out << "# capacity_storage available_bytes=";
  if (error || bytes == std::uintmax_t(-1))
    out << "unknown field_space=unknown";
  else {
    bool const shortfall = !lower || bytes < *lower;
    out << bytes
        << " field_space=" << (shortfall ? "shortfall" : "unconfirmed");
  }
  out << " package_bytes=unknown peak_rss_bytes=unknown";
  session.Report(out.str());
}
} // namespace

void CheckFieldCapacity(input::InputSession const& session,
                        amrex::AmrMesh const& mesh,
                        SpongeDefinition const& sponge,
                        std::string const& directory) {
  bool const native = case_io::CheckGeneratedFieldLayout(mesh);
  if (native && session.Enabled())
    session.Report("# case_fields=vismf records=mpio");
  int const levels = mesh.finestLevel() + 1;
  // Reuse each archive count in the preflight report. Ordinary writes
  // need only the limit checks and allocate no reporting storage.
  std::optional<LocalFields> report;
  if (session.CheckOnly())
    report.emplace(levels);
  // L0 was checked before splitting. Only retained boxes enter each
  // independent archive, including cells covered by the next level.
  for (int level = 1; level < levels; ++level) {
    Long const cells = mesh.boxArray(level).numPts();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        MacroFieldFits(cells),
        "Refined InitialMacros exceeds MPI byte offset range.");
    if (report)
      report->Cells(level) = cells;
  }
  auto const base = CountBaseFields(mesh, sponge, session.CheckOnly());
  if (!report)
    return;
  auto& global = *report;
  global.Boxes(0) = mesh.boxArray(0).size();
  global.Cells(0) = mesh.boxArray(0).numPts();
  LocalFields rank(levels);
  rank.Boxes(0) = base.local_boxes;
  rank.Cells(0) = base.local_cells;
  for (int l = 1; l < levels; ++l) {
    auto const& boxes = mesh.boxArray(l);
    amrex::FabArrayBase const local(boxes, mesh.DistributionMap(l), 1, 0);
    global.Boxes(l) = boxes.size();
    grid::ForEachOwnedBox(local, [&](int id) {
      ++rank.Boxes(l);
      rank.Cells(l) += boxes[id].numPts();
    });
  }
  Long const patches = base.patches;
  global.Sponge() = base.sponge_cells;
  rank.Sponge() = base.local_sponge;

  global.SetPeak(levels);
  rank.SetPeak(levels);
  rank.Max();
  if (!pd::IOProcessor())
    return;

  Long boxes = 0, cells = 0, leaves = 0;
  for (int l = 0; l < levels; ++l) {
    Long const covered = l + 1 < levels ? global.Cells(l + 1) / 8 : 0;
    Long const leaf = global.Cells(l) - covered;
    std::ostringstream row;
    row << "# capacity level=" << l << " boxes=" << global.Boxes(l)
        << " cells=" << global.Cells(l) << " leaf_cells=" << leaf
        << " macro_bytes=" << global.Cells(l) * MacroCellBytes
        << " max_rank_macro_bytes=" << rank.Cells(l) * MacroCellBytes
        << " domain_cells=" << mesh.Geom(l).Domain().numPts()
        << " max_rank_boxes=" << rank.Boxes(l)
        << " max_rank_cells=" << rank.Cells(l);
    session.Report(row.str());
    boxes += global.Boxes(l);
    cells += global.Cells(l);
    leaves += leaf;
  }
  // V24 stores six 64-bit Index words and six Boxes bounds per field patch.
  // VisMF uses text headers with layout-dependent lengths. Count payload
  // only for that lower bound, never the V24 binary index.
  auto const index =
      native ? 0 : (boxes + patches) * 12 * sizeof(std::uint64_t);
  auto const strength = global.Sponge() * sizeof(amrex::Real);
  auto const lower = TotalBytes(cells, strength + index);
  std::ostringstream line;
  line << "# capacity levels=" << levels << " boxes=" << boxes
       << " cells=" << cells << " leaf_cells=" << leaves
       << " macro_bytes=" << Format(TotalBytes(cells, 0))
       << " sponge_cells=" << global.Sponge() << " sponge_bytes=" << strength
       << " max_rank_sponge_bytes=" << rank.Sponge() * sizeof(amrex::Real)
       << " sponge_boxes=" << patches
       << " field_bytes=" << Format(TotalBytes(cells, strength))
       << " field_index_bytes=" << (native ? "unknown" : std::to_string(index))
       << " field_archive_lower_bytes=" << Format(lower)
       << " peak_rank_field_bytes=" << rank.Peak() * sizeof(amrex::Real)
       << " peak_global_field_bytes=" << global.Peak() * sizeof(amrex::Real)
       << " ranks=" << pd::NProcs();
  session.Report(line.str());
  ReportSpace(session, directory, lower);
}

void CheckFinestTransport(input::InputSession const& session,
                          EbSurface const& surface,
                          amrex::AmrMesh const& mesh) {
  int const finest = mesh.finestLevel();
  auto const& geometry = mesh.Geom(finest);
  auto const data =
      BuildEbGeometry(surface, 0, mesh.boxArray(finest),
                      mesh.DistributionMap(finest), geometry, nullptr);
  AuditGeneratedTransport(data, geometry, EbNeighborhood::Audit);
  auto const fluid = grid::LocalSlots(data.fluid);
  auto const plans = grid::LocalSlots(data.plans);

  // These are element bytes in the existing finest-level data, excluding
  // vector slack, allocators, EB2 scratch space and later sampling buffers.
  enum Column { Facets, Sources, Routes, Bytes, Columns };
  std::array<Long, Columns> local{};
  auto count = [&](auto const& records) {
    local[Bytes] += records.size() * sizeof(records.front());
  };
  count(fluid);
  count(plans);
  for (auto const& block : fluid) {
    local[Facets] += block.facets.size();
    count(block.facets);
    count(block.fluid_cells);
    for (auto const& facet : block.facets)
      count(facet.vertices);
  }
  for (auto const& block : plans) {
    local[Sources] += block.sources.size();
    count(block.sources);
    count(block.boundaries);
    count(block.gradients);
    for (auto const& gradient : block.gradients)
      count(gradient.neighbors);
    for (auto const& source : block.sources)
      for (auto const& direction : source.directions) {
        local[Routes] += direction.routes.size();
        count(direction.routes);
      }
  }
  auto peak = local;
  pd::ReduceLongMax(peak.data(), Columns);
  // The aggregate is diagnostic. Do not sum the byte column, or any
  // counts for which the maximum per rank cannot prove a safe sum.
  bool const fits = std::max({peak[Facets], peak[Sources], peak[Routes]}) <=
                    std::numeric_limits<Long>::max() / pd::NProcs();
  if (fits)
    pd::ReduceLongSum(local.data(), Bytes);
  if (!pd::IOProcessor())
    return;
  auto total = [&](Column i) {
    return fits ? std::to_string(local[i]) : "unknown";
  };
  // Each raw route contributes at most two (block,block) pairs before
  // coalescing. The current writer gathers four words per distinct pair.
  constexpr auto pair_limit = std::numeric_limits<int>::max() / 4;
  std::ostringstream line;
  line << "# capacity_eb level=" << finest << " triangles=" << surface.triangles
       << " facets=" << total(Facets) << " sources=" << total(Sources)
       << " routes=" << total(Routes)
       << " max_rank_record_bytes=" << peak[Bytes]
       << " route_pair_limit=" << pair_limit << " route_pair_bound="
       << (fits && local[Routes] <= pair_limit / 2 ? "fits" : "unknown")
       << " halo_limit_doubles_per_rank=" << std::numeric_limits<int>::max()
       << " halo_bytes=unknown";
  session.Report(line.str());
}

} // namespace lbm3d::preprocess
