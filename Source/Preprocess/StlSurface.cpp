#include "StlSurface.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <array>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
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

void Expect(std::istream& input, std::string const& expected,
            std::string const& path) {
  std::string token;
  if (!(input >> token) || token != expected) {
    throw std::runtime_error("Malformed ASCII STL '" + path + "': expected " +
                             expected + ".");
  }
}

StlShard ReadAscii(std::ifstream& input, std::string const& path, int rank,
                   int ranks) {
  std::string line;
  std::string opening;
  if (!std::getline(input, line)) {
    throw std::runtime_error("STL '" + path +
                             "' is neither a valid binary nor ASCII STL.");
  }
  std::istringstream opening_line(line);
  if (!(opening_line >> opening) || opening != "solid") {
    throw std::runtime_error("STL '" + path +
                             "' is neither a valid binary nor ASCII STL.");
  }
  StlShard shard;
  std::string token;
  while (input >> token) {
    if (token == "endsolid") {
      std::getline(input, line);
      if (input >> token) {
        throw std::runtime_error("ASCII STL '" + path +
                                 "' has data after endsolid.");
      }
      return shard;
    }
    if (token != "facet") {
      throw std::runtime_error("Malformed ASCII STL '" + path +
                               "': expected facet or endsolid.");
    }
    Expect(input, "normal", path);
    double ignored_normal[3];
    if (!(input >> ignored_normal[0] >> ignored_normal[1] >>
          ignored_normal[2])) {
      throw std::runtime_error("Malformed ASCII STL '" + path +
                               "': invalid facet normal.");
    }
    Expect(input, "outer", path);
    Expect(input, "loop", path);
    Triangle triangle{};
    for (Point3& vertex : triangle.vertices) {
      Expect(input, "vertex", path);
      if (!(input >> vertex[0] >> vertex[1] >> vertex[2])) {
        throw std::runtime_error("Malformed ASCII STL '" + path +
                                 "': invalid vertex.");
      }
    }
    Expect(input, "endloop", path);
    Expect(input, "endfacet", path);
    if (shard.triangle_count % ranks == static_cast<std::uint64_t>(rank)) {
      shard.triangles.push_back({shard.triangle_count, triangle});
    }
    ++shard.triangle_count;
  }
  throw std::runtime_error("ASCII STL '" + path + "' has no endsolid.");
}

} // namespace

StlShard ReadBinaryStlShard(std::string const& path, MPI_Comm comm) {
  int rank = 0;
  int ranks = 0;
  BL_MPI_REQUIRE(MPI_Comm_rank(comm, &rank));
  BL_MPI_REQUIRE(MPI_Comm_size(comm, &ranks));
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
  if (file_size != static_cast<MPI_Offset>(84 + 50 * total)) {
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
  shard.vertices_are_fp32 = true;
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

StlShard ReadStlShard(std::string const& path, MPI_Comm comm) {
  int rank = 0;
  int ranks = 0;
  BL_MPI_REQUIRE(MPI_Comm_rank(comm, &rank));
  BL_MPI_REQUIRE(MPI_Comm_size(comm, &ranks));
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  std::streamoff const size =
      input ? static_cast<std::streamoff>(input.tellg()) : -1;
  int const local_readable = input && size >= 0;
  int all_readable = 0;
  BL_MPI_REQUIRE(
      MPI_Allreduce(&local_readable, &all_readable, 1, MPI_INT, MPI_MIN, comm));
  if (!all_readable) {
    throw std::runtime_error("STL geometry '" + path +
                             "' must be readable on every MPI rank.");
  }
  input.seekg(0);
  std::array<char, 84> header{};
  int binary = 0;
  if (size >= static_cast<std::streamoff>(header.size()) &&
      input.read(header.data(), header.size())) {
    std::uint32_t const count = ReadU32(header.data() + 80);
    binary = static_cast<std::uint64_t>(size) == 84ULL + 50ULL * count;
  }
  int binary_min = 0;
  int binary_max = 0;
  BL_MPI_REQUIRE(
      MPI_Allreduce(&binary, &binary_min, 1, MPI_INT, MPI_MIN, comm));
  BL_MPI_REQUIRE(
      MPI_Allreduce(&binary, &binary_max, 1, MPI_INT, MPI_MAX, comm));
  if (binary_min != binary_max) {
    throw std::runtime_error("MPI ranks see different STL formats at '" + path +
                             "'; use one shared geometry file.");
  }
  if (binary) {
    input.close();
    return ReadBinaryStlShard(path, comm);
  }
  input.clear();
  input.seekg(0);
  return ReadAscii(input, path, rank, ranks);
}

} // namespace lbm3d::preprocess
