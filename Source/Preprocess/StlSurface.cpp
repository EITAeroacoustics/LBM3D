#include <AMReX_BLProfiler.H>
#include "StlSurface.H"

#include <AMReX.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_NFiles.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParallelReduce.H>
#include <AMReX_PODVector.H>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace lbm3d::preprocess {
namespace {

namespace pd = amrex::ParallelDescriptor;
using amrex::Long;

static_assert(std::numeric_limits<std::streamoff>::digits >= 63);
static_assert(std::numeric_limits<Long>::digits >= 63);

std::uint32_t ReadU32(char const* bytes) noexcept {
  return static_cast<unsigned char>(bytes[0]) |
         (std::uint32_t(static_cast<unsigned char>(bytes[1])) << 8) |
         (std::uint32_t(static_cast<unsigned char>(bytes[2])) << 16) |
         (std::uint32_t(static_cast<unsigned char>(bytes[3])) << 24);
}

float ReadF32(char const* bytes) noexcept {
  std::uint32_t const bits = ReadU32(bytes);
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

} // namespace

StlShard ReadBinaryStlShard(std::string const& path, MPI_Comm comm) {
  BL_PROFILE("LBM.ReadBinaryStlShard");
  // NFilesIter reports an open failure as fatal. Reject missing paths on
  // the caller's communicator before starting the independent readers.
  std::ifstream probe(path, std::ios::binary);
  Long readable = static_cast<bool>(probe);
  amrex::ParallelAllReduce::Min(readable, comm);
  if (!readable)
    throw std::runtime_error("Binary STL geometry '" + path +
                             "' must be readable on every MPI rank.");
  if (!amrex::Initialized())
    return detail::ReadStlStream(path, comm, probe, [&] { probe.close(); });
  probe.close();

  // NFilesIter uses global rank IDs. A singleton reader list per process
  // allows concurrent, disjoint reads even for a reordered subcommunicator.
  amrex::NFilesIter reader(path, amrex::Vector<int>{pd::MyProc()});
  if (!reader.ReadyToRead())
    throw std::logic_error("Missing local AMReX STL reader.");
  return detail::ReadStlStream(path, comm, reader.Stream(), [&] { ++reader; });
}

StlShard detail::ReadStlStream(std::string const& path, MPI_Comm comm,
                               std::istream& input,
                               std::function<void()> const& close) {
  int const rank = pd::MyProc(comm);
  int const ranks = pd::NProcs(comm);
  input.seekg(0, std::ios::end);
  Long const file_size = static_cast<std::streamoff>(input.tellg());
  Long minimum_size = file_size;
  Long maximum_size = file_size;
  amrex::ParallelAllReduce::Min(minimum_size, comm);
  amrex::ParallelAllReduce::Max(maximum_size, comm);
  if (minimum_size != maximum_size || minimum_size < 84) {
    input.clear();
    close();
    throw std::runtime_error("MPI ranks see different or truncated binary STL "
                             "geometry at '" +
                             path + "'.");
  }
  auto read_exact = [&](char* data, std::streamsize bytes) {
    input.read(data, bytes);
    return input.good() && input.gcount() == bytes;
  };
  input.seekg(0, std::ios::beg);
  std::array<char, 84> header{};
  bool const complete = read_exact(header.data(), header.size());
  Long const total = complete ? ReadU32(header.data() + 80) : 0;
  Long valid[] = {complete, file_size == 84 + 50 * total};
  amrex::ParallelAllReduce::Min(valid, 2, comm);
  // Bound the largest shard on every rank before narrowing the local size.
  auto const max_local = (total + ranks - 1) / ranks;
  constexpr auto max_facets = std::numeric_limits<std::ptrdiff_t>::max() /
                              static_cast<Long>(sizeof(SurfaceTriangle));
  if (!valid[0] || !valid[1] || max_local > max_facets) {
    input.clear();
    close();
    if (!valid[0])
      throw std::runtime_error("Incomplete binary STL header read: " + path);
    if (!valid[1])
      throw std::runtime_error("Distributed STL input '" + path +
                               "' must be binary STL with 50-byte facet "
                               "records; convert ASCII STL to binary.");
    throw std::length_error("Binary STL shard exceeds host capacity.");
  }

  // UINT32_MAX facets times INT_MAX ranks fits in an AMReX Long.
  Long const first = total * rank / ranks;
  Long const last = total * (rank + 1) / ranks;
  constexpr int records_per_read = 81920;
  auto const capacity = std::min<Long>(last - first, records_per_read);
  amrex::PODVector<char> buffer;
  buffer.resize(50 * capacity, amrex::GrowthStrategy::Exact);
  StlShard shard;
  shard.triangle_count = total;
  shard.triangles.resize(static_cast<std::size_t>(last - first),
                         amrex::GrowthStrategy::Exact);
  Long failed_at = file_size;
  if (first < last)
    input.seekg(84 + 50 * first, std::ios::beg);
  for (Long position = 0; position < last - first;
       position += records_per_read) {
    int const records = static_cast<int>(
        std::min<Long>(records_per_read, last - first - position));
    if (!read_exact(buffer.data(), 50 * records)) {
      failed_at = 84 + 50 * (first + position);
      break;
    }
    // The CPU loop completes before the next batch reuses the buffer.
    auto const* batch = buffer.data();
    auto* triangles = shard.triangles.data();
    amrex::ParallelFor(records, [=](int record) noexcept {
      char const* bytes = batch + 50 * record;
      Triangle triangle{};
      for (int vertex = 0; vertex < 3; ++vertex) {
        for (int axis = 0; axis < 3; ++axis) {
          triangle.vertices[vertex][axis] =
              ReadF32(bytes + 12 + 12 * vertex + 4 * axis);
        }
      }
      auto const slot = position + record;
      triangles[slot] = {first + slot, triangle};
    });
  }
  // All batches start before EOF. Report the earliest failed batch and
  // close status together, without synchronizing after every read.
  input.clear();
  close();
  Long status[] = {failed_at, !input.fail()};
  amrex::ParallelAllReduce::Min(status, 2, comm);
  if (status[0] != file_size)
    throw std::runtime_error("Incomplete binary STL batch starting at byte " +
                             std::to_string(status[0]) + " in " + path);
  if (!status[1])
    throw std::runtime_error("Failed to close binary STL: " + path);
  return shard;
}

} // namespace lbm3d::preprocess
