#include <AMReX_BLProfiler.H>
#include "StlSurface.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_PODVector.H>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace lbm3d::preprocess {
namespace {

std::uint32_t ReadU32(char const* bytes) {
  return static_cast<unsigned char>(bytes[0]) |
         (std::uint32_t(static_cast<unsigned char>(bytes[1])) << 8) |
         (std::uint32_t(static_cast<unsigned char>(bytes[2])) << 16) |
         (std::uint32_t(static_cast<unsigned char>(bytes[3])) << 24);
}

float ReadF32(char const* bytes) {
  std::uint32_t const bits = ReadU32(bytes);
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

} // namespace

StlShard ReadBinaryStlShard(std::string const& path, MPI_Comm comm) {
  BL_PROFILE("LBM.ReadBinaryStlShard");
  namespace pd = amrex::ParallelDescriptor;
  int const rank = pd::MyProc(comm);
  int const ranks = pd::NProcs(comm);
  // ParallelDescriptor reductions use the AMReX communicator. Keep a
  // checked collective for readers explicitly using a different communicator.
  auto reduce_min = [comm](int* values, int count) {
    if (comm == pd::Communicator()) {
      pd::ReduceIntMin(values, count);
    } else {
      BL_MPI_REQUIRE(
          MPI_Allreduce(MPI_IN_PLACE, values, count, MPI_INT, MPI_MIN, comm));
    }
  };
  std::ifstream input(path, std::ios::binary);
  int all_readable = static_cast<bool>(input);
  reduce_min(&all_readable, 1);
  if (!all_readable) {
    throw std::runtime_error("Binary STL geometry '" + path +
                             "' must be readable on every MPI rank.");
  }
  input.close();
  MPI_File file;
  BL_MPI_REQUIRE(
      MPI_File_open(comm, path.c_str(), MPI_MODE_RDONLY, MPI_INFO_NULL, &file));
  MPI_Offset file_size = 0;
  BL_MPI_REQUIRE(MPI_File_get_size(file, &file_size));
  MPI_Offset minimum_size = 0;
  MPI_Offset maximum_size = 0;
  BL_MPI_REQUIRE(
      MPI_Allreduce(&file_size, &minimum_size, 1, MPI_OFFSET, MPI_MIN, comm));
  BL_MPI_REQUIRE(
      MPI_Allreduce(&file_size, &maximum_size, 1, MPI_OFFSET, MPI_MAX, comm));
  if (minimum_size != maximum_size ||
      minimum_size < static_cast<MPI_Offset>(84)) {
    BL_MPI_REQUIRE(MPI_File_close(&file));
    throw std::runtime_error("MPI ranks see different or truncated binary STL "
                             "geometry at '" +
                             path + "'.");
  }
  // MPI-IO can return success at EOF even for an incomplete record.
  auto read_exact = [&](MPI_Offset offset, char* data, int bytes) {
    MPI_Status status{};
    if (MPI_File_read_at_all(file, offset, data, bytes, MPI_BYTE, &status) !=
        MPI_SUCCESS)
      return false;
    int received = 0;
    return MPI_Get_count(&status, MPI_BYTE, &received) == MPI_SUCCESS &&
           received == bytes;
  };
  std::array<char, 84> header{};
  bool const complete = read_exact(0, header.data(), int(header.size()));
  std::uint64_t const total = complete ? ReadU32(header.data() + 80) : 0;
  int valid[] = {complete,
                 file_size == static_cast<MPI_Offset>(84 + 50 * total)};
  reduce_min(valid, 2);
  if (!valid[0] || !valid[1]) {
    BL_MPI_REQUIRE(MPI_File_close(&file));
    if (!valid[0])
      throw std::runtime_error("Incomplete binary STL header read: " + path);
    throw std::runtime_error("Distributed STL input '" + path +
                             "' must be binary STL with 50-byte facet "
                             "records; convert ASCII STL to binary.");
  }

  std::uint64_t const first = total * static_cast<std::uint64_t>(rank) / ranks;
  std::uint64_t const last =
      total * static_cast<std::uint64_t>(rank + 1) / ranks;
  constexpr int records_per_read = 81920;
  // Even an empty shard participates in all collective rounds with count zero.
  auto const capacity =
      std::clamp<std::uint64_t>(last - first, 1, records_per_read);
  amrex::PODVector<char> buffer;
  buffer.resize(50 * capacity, amrex::GrowthStrategy::Exact);
  StlShard shard;
  shard.triangle_count = total;
  shard.triangles.reserve(static_cast<std::size_t>(last - first));
  std::uint64_t const max_local =
      (total + static_cast<std::uint64_t>(ranks) - 1) / ranks;
  MPI_Offset failed_at = file_size;
  for (std::uint64_t position = 0; position < max_local;
       position += records_per_read) {
    int const records = static_cast<int>(
        failed_at == file_size && position < last - first
            ? std::min<std::uint64_t>(records_per_read, last - first - position)
            : 0);
    MPI_Offset const offset =
        records > 0 ? static_cast<MPI_Offset>(84 + 50 * (first + position)) : 0;
    // Keep joining collective rounds with zero bytes after a short read.
    if (!read_exact(offset, buffer.data(), 50 * records)) {
      if (failed_at == file_size)
        failed_at = offset;
      continue;
    }
    for (int record = 0; record < records; ++record) {
      char const* bytes = buffer.data() + 50 * record;
      Triangle triangle{};
      for (int vertex = 0; vertex < 3; ++vertex) {
        for (int axis = 0; axis < 3; ++axis) {
          triangle.vertices[vertex][axis] =
              ReadF32(bytes + 12 + 12 * vertex + 4 * axis);
        }
      }
      shard.triangles.push_back(
          {first + position + static_cast<std::uint64_t>(record), triangle});
    }
  }
  // All batches start before EOF. Report the earliest failed batch and
  // close status together, without synchronizing after every read.
  bool const closed = MPI_File_close(&file) == MPI_SUCCESS;
  MPI_Offset status[] = {failed_at, closed};
  BL_MPI_REQUIRE(
      MPI_Allreduce(MPI_IN_PLACE, status, 2, MPI_OFFSET, MPI_MIN, comm));
  if (status[0] != file_size)
    throw std::runtime_error("Incomplete binary STL batch starting at byte " +
                             std::to_string(status[0]) + " in " + path);
  if (!status[1])
    throw std::runtime_error("Failed to close binary STL: " + path);
  return shard;
}

} // namespace lbm3d::preprocess
