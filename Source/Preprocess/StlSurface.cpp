#include <AMReX_BLProfiler.H>
#include "StlSurface.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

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
  int rank = 0;
  int ranks = 0;
  BL_MPI_REQUIRE(MPI_Comm_rank(comm, &rank));
  BL_MPI_REQUIRE(MPI_Comm_size(comm, &ranks));
  std::ifstream input(path, std::ios::binary);
  int const local_readable = static_cast<bool>(input);
  int all_readable = 0;
  BL_MPI_REQUIRE(
      MPI_Allreduce(&local_readable, &all_readable, 1, MPI_INT, MPI_MIN, comm));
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
  std::array<char, 84> header{};
  BL_MPI_REQUIRE(MPI_File_read_at_all(file, 0, header.data(),
                                      static_cast<int>(header.size()), MPI_BYTE,
                                      MPI_STATUS_IGNORE));
  std::uint64_t const total = ReadU32(header.data() + 80);
  int const valid_binary =
      file_size == static_cast<MPI_Offset>(84 + 50 * total);
  int all_valid_binary = 0;
  BL_MPI_REQUIRE(MPI_Allreduce(&valid_binary, &all_valid_binary, 1, MPI_INT,
                               MPI_MIN, comm));
  if (!all_valid_binary) {
    BL_MPI_REQUIRE(MPI_File_close(&file));
    throw std::runtime_error("Distributed STL input '" + path +
                             "' must be binary STL with 50-byte facet "
                             "records; convert ASCII STL to binary.");
  }

  std::uint64_t const first = total * static_cast<std::uint64_t>(rank) / ranks;
  std::uint64_t const last =
      total * static_cast<std::uint64_t>(rank + 1) / ranks;
  constexpr int records_per_read = 81920;
  std::vector<char> buffer(50 * records_per_read);
  StlShard shard;
  shard.triangle_count = total;
  shard.triangles.reserve(static_cast<std::size_t>(last - first));
  std::uint64_t const max_local =
      (total + static_cast<std::uint64_t>(ranks) - 1) / ranks;
  for (std::uint64_t position = 0; position < max_local;
       position += records_per_read) {
    int const records = static_cast<int>(
        position < last - first
            ? std::min<std::uint64_t>(records_per_read, last - first - position)
            : 0);
    MPI_Offset const offset =
        records > 0 ? static_cast<MPI_Offset>(84 + 50 * (first + position)) : 0;
    BL_MPI_REQUIRE(MPI_File_read_at_all(file, offset, buffer.data(),
                                        50 * records, MPI_BYTE,
                                        MPI_STATUS_IGNORE));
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
  BL_MPI_REQUIRE(MPI_File_close(&file));
  return shard;
}

} // namespace lbm3d::preprocess
