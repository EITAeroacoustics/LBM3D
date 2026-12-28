#include <BlockCellLookup.H>
#include <AMReX_BLProfiler.H>
#include "EbPackageWriter.H"
#include "GeneratedPackage.H"
#include "EbBlockCodec.H"
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include "BlockArchive.H"
#include "OwnedRecordIndex.H"
#include <fstream>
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
                std::span<case_io::EbBlock const> plans) {
  namespace pd = amrex::ParallelDescriptor;
  using Word = amrex::Long;
  std::map<std::pair<int, int>, std::array<Word, 2>> counts;
  grid::BlockCellLookup cells(boxes);
  std::vector<std::pair<case_io::CellIndex, int>> keys;
  for (auto const& block : plans) {
    cells.Bind(block.box_id);
    auto add = [&](case_io::CellIndex const& cell, int phase) {
      int const id = cells.Find(cell);
      AMREX_ALWAYS_ASSERT(id >= 0);
      if (id == block.box_id)
        return;
      ++counts[std::minmax(block.box_id, id)][phase];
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
  // The I/O rank contributes zero words and merges remote edges directly
  // into its local map. Keep the original bound on all ranks' combined words.
  if (!pd::IOProcessor()) {
    send.reserve(width * counts.size());
    for (auto const& [edge, n] : counts)
      send.insert(send.end(), {edge.first, edge.second, n[0], n[1]});
    counts.clear();
  }
  int const remote_limit = INT_MAX - int(width * counts.size());
  int const root = pd::IOProcessorNumber();
  auto sizes = pd::Gather(int(send.size()), root);
  std::vector<int> offsets;
  int total = 0;
  for (int n : sizes) {
    AMREX_ALWAYS_ASSERT(n <= remote_limit - total);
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

void WriteWork(std::string const& directory, amrex::BoxArray const& boxes,
               std::span<case_io::EbBlock const> plans) {
  namespace mpi = amrex::ParallelDescriptor;
  int failed = 0;
  // Store rank-independent counts, including arrivals owned by a different box.
  constexpr amrex::Long stride = 2;
  amrex::Long const words = stride * boxes.size();
  amrex::Vector<amrex::Long> counts(words, 0);
  grid::BlockCellLookup cells(boxes);
  for (auto const& block : plans) {
    counts.at(stride * block.box_id) = block.sources.size();
    cells.Bind(block.box_id);
    for (auto const& source : block.sources)
      for (auto const& direction : source.directions)
        for (auto const& route : direction.routes) {
          int const id = cells.Find(route.target);
          AMREX_ALWAYS_ASSERT(id >= 0);
          ++counts[stride * id + 1];
        }
  }
  // ReduceLongSum takes an int count. The two words per box are independent.
  for (amrex::Long first = 0; first < words;) {
    int const n =
        static_cast<int>(std::min<amrex::Long>(INT_MAX, words - first));
    mpi::ReduceLongSum(counts.data() + first, n, mpi::IOProcessorNumber());
    first += n;
  }
  if (mpi::IOProcessor()) {
    std::ofstream out(directory + "/EbWork");
    for (int b = 0; b < boxes.size(); ++b)
      out << b << " " << counts[stride * b] << " " << counts[stride * b + 1]
          << "\n";
    out.close();
    failed = !out;
  }
  mpi::ReduceIntMax(failed);
  if (failed)
    throw std::runtime_error("Cannot write EB2 work counts.");
}
} // namespace

template <class Plans>
static void
WriteEbBlocks(std::string const& directory, int level, int subdivisions,
              amrex::Geometry const& geometry, amrex::BoxArray const& boxes,
              amrex::DistributionMapping const& mapping, Plans const& records) {
  auto const slots = case_io::OwnedRecordIndex(boxes, mapping, records);
  auto const plans = case_io::LocalRecords(records);
  BL_PROFILE("LBM.WriteEbBlocks");
  WriteWork(directory, boxes, plans);
  try {
    auto transfer = [&](int id, auto& record) {
      auto const slot = slots[id];
      if (slot == plans.size())
        throw std::runtime_error("Missing EB2 block.");
      case_io::detail::EbBlockCodec codec(record);
      codec.Transfer(plans[slot], level, subdivisions, geometry, boxes);
    };
    auto bytes = [&](int id) {
      case_io::detail::EbBlockSize size;
      transfer(id, size);
      return size.bytes;
    };
    auto scratch = case_io::HostStorage<char>();
    case_io::WritePackedRecords(
        directory + "/EB2", slots.layout, bytes,
        {scratch, [&](int id, std::span<char> data) { transfer(id, data); }});
  } catch (std::exception const& error) {
    throw std::runtime_error(std::string("V24 EB2 write failed. ") +
                             error.what());
  }
}

template <class Plans>
static void WriteTransport(std::string const& directory, int level,
                           int subdivisions, amrex::Geometry const& geometry,
                           amrex::BoxArray const& boxes,
                           amrex::DistributionMapping const& mapping,
                           Plans const& records, std::string const& samples) {
  auto const layout_error =
      grid::CellLayoutError(boxes, mapping, &geometry.Domain());
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(layout_error.empty(),
                                   "EB2 package: " + layout_error);
  WriteEbBlocks(directory, level, subdivisions, geometry, boxes, mapping,
                records);
  namespace mpi = amrex::ParallelDescriptor;
  int failed = 0;
  WritePairs(directory, geometry, boxes, case_io::LocalRecords(records));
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

void WriteEbBlocksWithSamples(std::string const& directory, int level,
                              int subdivisions, amrex::Geometry const& geometry,
                              amrex::BoxArray const& boxes,
                              amrex::DistributionMapping const& mapping,
                              std::vector<case_io::EbBlock> const& plans,
                              std::string const& samples) {
  WriteTransport(directory, level, subdivisions, geometry, boxes, mapping,
                 plans, samples);
}

void case_io::WriteGeneratedTransport(std::string const& directory, int level,
                                      int subdivisions,
                                      amrex::Geometry const& geometry,
                                      TransportLayout const& plans,
                                      std::string const& samples) {
  WriteTransport(directory, level, subdivisions, geometry, plans.boxArray(),
                 plans.DistributionMap(), plans, samples);
}
} // namespace lbm3d
