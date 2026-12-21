#include <StlSurface.H>
#include "TestCheck.H"

#include <mpi.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace {

enum class Failure { None, Header, Batch, Close };
Failure inject = Failure::None;

void WriteU32(std::ofstream& output, std::uint32_t value) {
  std::array<char, 4> bytes{};
  for (int index = 0; index < 4; ++index) {
    bytes[index] = static_cast<char>(value >> (8 * index));
  }
  output.write(bytes.data(), bytes.size());
}

void WriteF32(std::ofstream& output, float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  WriteU32(output, bits);
}

void WriteBinary(std::string const& path) {
  std::ofstream output(path, std::ios::binary);
  std::array<char, 80> header{};
  std::memcpy(header.data(), "solid binary facets", 19);
  output.write(header.data(), header.size());
  WriteU32(output, 11);
  for (int face = 0; face < 11; ++face) {
    for (int coordinate = 0; coordinate < 3; ++coordinate) {
      WriteF32(output, 0.0F);
    }
    for (int vertex = 0; vertex < 3; ++vertex) {
      WriteF32(output, static_cast<float>(face));
      WriteF32(output, static_cast<float>(vertex));
      WriteF32(output, 0.0F);
    }
    output.put(0);
    output.put(0);
  }
}

void WriteAscii(std::string const& path) {
  std::ofstream output(path);
  output << "  solid facets\n";
  for (int face = 0; face < 11; ++face) {
    output << "facet normal 0 0 0\nouter loop\n";
    for (int vertex = 0; vertex < 3; ++vertex) {
      output << "vertex " << face << ' ' << vertex << " 0\n";
    }
    output << "endloop\nendfacet\n";
  }
  output << "endsolid facets\n";
}

} // namespace

// The failed rank still participates. A shorter PMPI read returns success
// with the actual byte count in status, as at EOF after the size check.
extern "C" int MPI_File_read_at_all(MPI_File file, MPI_Offset offset,
                                    void* data, int count, MPI_Datatype type,
                                    MPI_Status* status) {
  if (count && ((offset == 0 && inject == Failure::Header) ||
                (offset > 0 && inject == Failure::Batch)))
    --count;
  return PMPI_File_read_at_all(file, offset, data, count, type, status);
}

extern "C" int MPI_File_close(MPI_File* file) {
  int const status = PMPI_File_close(file);
  return inject == Failure::Close && status == MPI_SUCCESS ? MPI_ERR_IO
                                                           : status;
}

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  LBM_TEST_CHECK(argc == 2);
  int rank = 0;
  int ranks = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  std::string const path = argv[1];
  if (rank == 0) {
    WriteBinary(path);
    WriteAscii(path + ".ascii");
  }
  MPI_Barrier(MPI_COMM_WORLD);
  auto const shard =
      lbm3d::preprocess::ReadBinaryStlShard(path, MPI_COMM_WORLD);
  LBM_TEST_CHECK(shard.triangle_count == 11);
  std::uint64_t const first = 11ULL * rank / ranks;
  std::uint64_t const last = 11ULL * (rank + 1) / ranks;
  LBM_TEST_CHECK(shard.triangles.size() == last - first);
  for (std::uint64_t index = first; index < last; ++index) {
    auto const& triangle = shard.triangles[index - first];
    LBM_TEST_CHECK(triangle.id == index);
    for (int vertex = 0; vertex < 3; ++vertex) {
      LBM_TEST_CHECK(triangle.geometry.vertices[vertex][0] ==
                     static_cast<double>(index));
      LBM_TEST_CHECK(triangle.geometry.vertices[vertex][1] == vertex);
      LBM_TEST_CHECK(triangle.geometry.vertices[vertex][2] == 0.0);
    }
  }
  auto check_failure = [&](Failure failure, std::string const& diagnostic) {
    inject = rank == ranks - 1 ? failure : Failure::None;
    std::string message;
    try {
      lbm3d::preprocess::ReadBinaryStlShard(path, MPI_COMM_WORLD);
    } catch (std::runtime_error const& e) {
      message = e.what();
    }
    inject = Failure::None;
    LBM_TEST_CHECK(message.find(diagnostic) != std::string::npos);
  };
  check_failure(Failure::Header, "Incomplete binary STL header");
  check_failure(Failure::Batch,
                "Incomplete binary STL batch starting at byte " +
                    std::to_string(84 + 50 * (11ULL * (ranks - 1) / ranks)));
  check_failure(Failure::Close, "Failed to close binary STL");

  int rejected_ascii = 0;
  try {
    static_cast<void>(
        lbm3d::preprocess::ReadBinaryStlShard(path + ".ascii", MPI_COMM_WORLD));
  } catch (std::runtime_error const&) {
    rejected_ascii = 1;
  }
  int rejected_on_all_ranks = 0;
  MPI_Allreduce(&rejected_ascii, &rejected_on_all_ranks, 1, MPI_INT, MPI_MIN,
                MPI_COMM_WORLD);
  LBM_TEST_CHECK(rejected_on_all_ranks == 1);
  if (rank == 0) {
    std::ofstream truncated(path + ".truncated", std::ios::binary);
    truncated.put('x');
  }
  MPI_Barrier(MPI_COMM_WORLD);
  int rejected_truncated = 0;
  try {
    static_cast<void>(lbm3d::preprocess::ReadBinaryStlShard(path + ".truncated",
                                                            MPI_COMM_WORLD));
  } catch (std::runtime_error const&) {
    rejected_truncated = 1;
  }
  int truncated_rejected_on_all_ranks = 0;
  MPI_Allreduce(&rejected_truncated, &truncated_rejected_on_all_ranks, 1,
                MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  LBM_TEST_CHECK(truncated_rejected_on_all_ranks == 1);
  int rejected_missing = 0;
  try {
    auto const unavailable = ranks > 1 && rank == 0 ? path : path + ".missing";
    static_cast<void>(
        lbm3d::preprocess::ReadBinaryStlShard(unavailable, MPI_COMM_WORLD));
  } catch (std::runtime_error const&) {
    rejected_missing = 1;
  }
  int missing_rejected_on_all_ranks = 0;
  MPI_Allreduce(&rejected_missing, &missing_rejected_on_all_ranks, 1, MPI_INT,
                MPI_MIN, MPI_COMM_WORLD);
  LBM_TEST_CHECK(missing_rejected_on_all_ranks == 1);
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    std::filesystem::remove(path);
    std::filesystem::remove(path + ".ascii");
    std::filesystem::remove(path + ".truncated");
  }
  MPI_Finalize();
}
