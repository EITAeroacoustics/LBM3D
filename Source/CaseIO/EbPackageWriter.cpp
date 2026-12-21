#include <GridQuery.H>
#include <AMReX_BLProfiler.H>
#include "EbPackageWriter.H"
#include "EbBlockCodec.H"
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include "BlockArchive.H"
#include <sstream>
#include <LatticeShift.H>
#include <climits>
#include <map>
#include <algorithm>

namespace lbm3d {
namespace {
// All paths for an incident direction belong to a single source box.
// Coalesce exactly the same targets as ReflectedTargetRoutes before
// counting the two AA storage owners. Never gather individual routes.
void WritePairs(std::string const& directory, amrex::Geometry const& geometry,
                amrex::BoxArray const& boxes,
                std::vector<case_io::EbBlock> const& plans) {
  namespace pd = amrex::ParallelDescriptor;
  using Word = amrex::Long;
  std::map<std::pair<int, int>, std::array<Word, 2>> counts;
  std::vector<std::pair<case_io::CellIndex, int>> keys;
  for (auto const& block : plans) {
    auto add = [&](case_io::CellIndex const& cell, int phase) {
      amrex::IntVect iv(cell);
      if (boxes[block.box_id].contains(iv))
        return;
      auto hits = boxes.intersections(amrex::Box(iv, iv));
      AMREX_ALWAYS_ASSERT(hits.size() == 1);
      ++counts[std::minmax(block.box_id, hits.front().first)][phase];
    };
    for (auto const& source : block.sources)
      for (auto const& dir : source.directions) {
        keys.clear();
        for (auto const& route : dir.routes)
          keys.emplace_back(route.target, route.outgoing_direction);
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        for (auto const& [cell, q] : keys) {
          case_io::CellIndex slot;
          AMREX_ALWAYS_ASSERT(ShiftCell(cell, q, -1, geometry, slot));
          add(slot, 0);
          add(cell, 1);
        }
      }
  }
  constexpr int width = 4;
  AMREX_ALWAYS_ASSERT(counts.size() <= std::size_t(INT_MAX / width));
  std::vector<Word> send;
  send.reserve(width * counts.size());
  for (auto const& [edge, n] : counts)
    send.insert(send.end(), {edge.first, edge.second, n[0], n[1]});
  counts.clear();
  int const root = pd::IOProcessorNumber();
  auto sizes = pd::Gather(int(send.size()), root);
  std::vector<int> offsets;
  int total = 0;
  for (int n : sizes) {
    AMREX_ALWAYS_ASSERT(n <= INT_MAX - total);
    offsets.push_back(total);
    total += n;
  }
  std::vector<Word> data(total);
  pd::Gatherv(send.data(), int(send.size()), data.data(), sizes, offsets, root);
  int failed = 0;
  if (pd::IOProcessor()) {
    for (int i = 0; i < total; i += width) {
      auto& n = counts[{int(data[i]), int(data[i + 1])}];
      n[0] += data[i + 2];
      n[1] += data[i + 3];
    }
    std::ifstream id(directory + "/EB2/Identity");
    std::string identity;
    failed = !std::getline(id, identity);
    std::ofstream out(directory + "/EbRoutes");
    out << "AA1 " << identity << '\n';
    auto hash = case_io::Digest(identity.data(), identity.size());
    for (auto const& [edge, n] : counts) {
      auto row = std::to_string(edge.first) + " " +
                 std::to_string(edge.second) + " " + std::to_string(n[0]) +
                 " " + std::to_string(n[1]);
      out << row << '\n';
      hash = case_io::Digest(row.data(), row.size(), hash);
    }
    out << "end " << hash << '\n';
    out.close();
    failed |= !out;
  }
  pd::ReduceIntMax(failed);
  if (failed)
    throw std::runtime_error("Cannot write EB2 route pairs in " + directory);
}
} // namespace

static void WriteEbBlocks(std::string const& directory, int level,
                          int subdivisions, amrex::Geometry const& geometry,
                          amrex::BoxArray const& boxes,
                          amrex::DistributionMapping const& mapping,
                          std::vector<case_io::EbBlock> const& plans) {
  BL_PROFILE("LBM.WriteEbBlocks");
  namespace mpi = amrex::ParallelDescriptor;
  int failed = 0;
  // Store rank-independent counts, including arrivals owned by a different box.
  amrex::Vector<amrex::Long> counts(2 * boxes.size(), 0);
  for (auto const& block : plans) {
    counts.at(2 * block.box_id) = block.sources.size();
    for (auto const& source : block.sources)
      for (auto const& direction : source.directions)
        for (auto const& route : direction.routes) {
          amrex::IntVect const iv(route.target);
          auto hits = boxes.intersections(amrex::Box(iv, iv));
          AMREX_ALWAYS_ASSERT(hits.size() == 1);
          ++counts[2 * hits.front().first + 1];
        }
  }
  mpi::ReduceLongSum(counts.data(), counts.size(), mpi::IOProcessorNumber());
  if (mpi::IOProcessor()) {
    std::ofstream out(directory + "/EbWork");
    for (int b = 0; b < boxes.size(); ++b)
      out << b << " " << counts[2 * b] << " " << counts[2 * b + 1] << "\n";
    out.close();
    failed = !out;
  }
  mpi::ReduceIntMax(failed);
  if (failed)
    throw std::runtime_error("Cannot write EB2 work counts.");
  std::vector<case_io::EbBlock const*> records(boxes.size());
  for (auto const& block : plans) {
    AMREX_ALWAYS_ASSERT(block.box_id >= 0 && block.box_id < boxes.size() &&
                        mapping[block.box_id] == mpi::MyProc() &&
                        !records[block.box_id]);
    records[block.box_id] = &block;
  }
  try {
    case_io::WriteArchive(directory + "/EB2", mapping, [&](int id) {
      if (!records[id])
        throw std::runtime_error("Missing EB2 block.");
      std::ostringstream stream;
      case_io::detail::EbBlockCodec codec(stream);
      codec.Transfer(*records[id], level, subdivisions, geometry, boxes);
      return std::move(stream).str();
    });
  } catch (std::exception const& error) {
    throw std::runtime_error(std::string("V24 EB2 write failed. ") +
                             error.what());
  }
}

void WriteEbBlocksWithSamples(std::string const& directory, int level,
                              int subdivisions, amrex::Geometry const& geometry,
                              amrex::BoxArray const& boxes,
                              amrex::DistributionMapping const& mapping,
                              std::vector<case_io::EbBlock> const& plans,
                              std::string const& samples) {
  auto const layout_error =
      grid::CellLayoutError(boxes, mapping, &geometry.Domain());
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(layout_error.empty(),
                                   "EB2 package: " + layout_error);
  WriteEbBlocks(directory, level, subdivisions, geometry, boxes, mapping,
                plans);
  namespace mpi = amrex::ParallelDescriptor;
  int failed = 0;
  WritePairs(directory, geometry, boxes, plans);
  if (mpi::IOProcessor()) {
    std::ifstream eb(directory + "/EB2/Identity");
    std::ifstream fluid(directory + "/Level" + std::to_string(level) +
                        "/Surfels/Identity");
    std::string a, b;
    failed = !std::getline(eb, a) || !std::getline(fluid, b);
    std::ofstream out(directory + "/EbSamples");
    out << "AA1 " << a << ' ' << b << '\n'
        << samples << "end " << case_io::Digest(samples.data(), samples.size())
        << '\n';
    out.close();
    failed |= !out;
  }
  mpi::ReduceIntMax(failed);
  if (failed)
    throw std::runtime_error("Cannot write EB2 sample dependencies in " +
                             directory);
}
} // namespace lbm3d
