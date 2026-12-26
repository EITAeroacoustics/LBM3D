#include <StlSurface.H>
#include "TestCheck.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParallelReduce.H>
#include <mpi.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

enum class Failure { None, Header, Batch, Close };
// Shorten one read after the reader measured the true file size.
class FaultBuffer : public std::filebuf {
public:
  explicit FaultBuffer(Failure failure) : failure_(failure) {}

protected:
  std::streamsize xsgetn(char* out, std::streamsize bytes) override {
    if ((reads_ == 0 && failure_ == Failure::Header) ||
        (reads_ == 1 && failure_ == Failure::Batch))
      --bytes;
    ++reads_;
    return std::filebuf::xsgetn(out, bytes);
  }

private:
  Failure failure_;
  int reads_ = 0;
};

lbm3d::preprocess::StlShard ReadWithFault(std::string const& path,
                                          MPI_Comm comm, Failure failure) {
  FaultBuffer buffer(failure);
  LBM_TEST_CHECK(buffer.open(path, std::ios::in | std::ios::binary));
  std::istream input(&buffer);
  return lbm3d::preprocess::detail::ReadStlStream(path, comm, input, [&] {
    if (!buffer.close() || failure == Failure::Close)
      input.setstate(std::ios::failbit);
  });
}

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

void WriteBinary(std::string const& path, int count) {
  std::ofstream output(path, std::ios::binary);
  std::array<char, 80> header{};
  std::memcpy(header.data(), "solid binary facets", 19);
  output.write(header.data(), header.size());
  WriteU32(output, count);
  for (int face = 0; face < count; ++face) {
    for (int coordinate = 0; coordinate < 3; ++coordinate) {
      WriteF32(output, 0.0F);
    }
    for (int vertex = 0; vertex < 3; ++vertex) {
      WriteF32(output, static_cast<float>(face));
      WriteF32(output, static_cast<float>(vertex));
      WriteF32(output, vertex == 1 ? -0.0F : 0.0F);
    }
    output.put(0);
    output.put(0);
  }
}

void CheckBinary(std::string const& path, amrex::Long count, int rank,
                 int ranks) {
  auto const shard =
      lbm3d::preprocess::ReadBinaryStlShard(path, MPI_COMM_WORLD);
  LBM_TEST_CHECK(shard.triangle_count == count);
  amrex::Long const first = count * rank / ranks;
  amrex::Long const last = count * (rank + 1) / ranks;
  LBM_TEST_CHECK(shard.triangles.size() == last - first);
  LBM_TEST_CHECK(shard.triangles.capacity() == shard.triangles.size());
  for (amrex::Long index = first; index < last; ++index) {
    auto const& triangle = shard.triangles[index - first];
    LBM_TEST_CHECK(triangle.id == index);
    for (int vertex = 0; vertex < 3; ++vertex) {
      LBM_TEST_CHECK(triangle.geometry.vertices[vertex][0] ==
                     static_cast<double>(index));
      LBM_TEST_CHECK(triangle.geometry.vertices[vertex][1] == vertex);
      double const z = triangle.geometry.vertices[vertex][2];
      LBM_TEST_CHECK(z == 0.0 && std::signbit(z) == (vertex == 1));
    }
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

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  LBM_TEST_CHECK(argc == 2);
  int rank = 0;
  int ranks = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &ranks);
  std::string const path = argv[1];
  if (rank == 0) {
    WriteBinary(path, 11);
    WriteAscii(path + ".ascii");
  }
  MPI_Barrier(MPI_COMM_WORLD);
  CheckBinary(path, 11, rank, ranks);
  amrex::Initialize(argc, argv, false);
  CheckBinary(path, 11, rank, ranks);
  auto check_failure = [&](Failure failure, std::string const& diagnostic) {
    auto const inject = rank == ranks - 1 ? failure : Failure::None;
    std::string message;
    try {
      ReadWithFault(path, MPI_COMM_WORLD, inject);
    } catch (std::runtime_error const& e) {
      message = e.what();
    }
    LBM_TEST_CHECK(message.find(diagnostic) != std::string::npos);
  };
  check_failure(Failure::Header, "Incomplete binary STL header");
  check_failure(Failure::Batch,
                "Incomplete binary STL batch starting at byte " +
                    std::to_string(84 + 50 * (11ULL * (ranks - 1) / ranks)));
  check_failure(Failure::Close, "Failed to close binary STL");

  // Reverse each group's rank order. A short header on one odd rank must
  // fail the whole odd group without changing the even group's shards.
  MPI_Comm group = MPI_COMM_NULL;
  MPI_Comm_split(MPI_COMM_WORLD, rank % 2, ranks - rank, &group);
  int local = 0, size = 0;
  MPI_Comm_rank(group, &local);
  MPI_Comm_size(group, &size);
  // Domain-local minima, the largest valid binary STL ID and no candidate.
  constexpr auto missing = std::numeric_limits<amrex::Long>::max();
  constexpr amrex::Long last_id = std::numeric_limits<std::uint32_t>::max() - 1;
  amrex::Long const first_id = 7 + rank % 2;
  amrex::Long ids[] = {local == 0 ? first_id : missing,
                       local == 0 ? last_id : missing, missing};
  amrex::ParallelAllReduce::Min(ids, 3, group);
  LBM_TEST_CHECK(ids[0] == first_id && ids[1] == last_id && ids[2] == missing);
  auto const inject = rank == 1 ? Failure::Header : Failure::None;
  try {
    auto const part = rank % 2 == 0
                          ? lbm3d::preprocess::ReadBinaryStlShard(path, group)
                          : ReadWithFault(path, group, inject);
    LBM_TEST_CHECK(rank % 2 == 0 && part.triangle_count == 11);
    auto const begin = 11ULL * local / size;
    LBM_TEST_CHECK(part.triangles.size() == 11ULL * (local + 1) / size - begin);
    for (std::size_t i = 0; i < part.triangles.size(); ++i)
      LBM_TEST_CHECK(part.triangles[i].id == begin + i);
  } catch (std::runtime_error const& e) {
    LBM_TEST_CHECK(rank % 2 == 1);
    LBM_TEST_CHECK(std::string(e.what()).find("Incomplete binary STL header") !=
                   std::string::npos);
  }
  MPI_Comm_free(&group);
  // Reject different file lengths before decoding either header.
  if (ranks > 1) {
    bool mismatch = false;
    try {
      lbm3d::preprocess::ReadBinaryStlShard(
          rank ? path : path + ".ascii",
          amrex::ParallelDescriptor::Communicator());
    } catch (std::runtime_error const& e) {
      mismatch = std::string(e.what()).find("different or truncated") !=
                 std::string::npos;
    }
    LBM_TEST_CHECK(mismatch);
  }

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

  auto check_size = [&](int count) {
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0)
      WriteBinary(path, count);
    MPI_Barrier(MPI_COMM_WORLD);
    CheckBinary(path, count, rank, ranks);
  };
  constexpr int batch = 81920;
  if (ranks == 1) {
    for (int count : {batch - 1, batch, batch + 1})
      check_size(count);
  } else if (ranks == 2) {
    // Even if rank 1 stops after a short read, rank 0 can finish the tail
    // before both ranks collectively report the same starting offset.
    check_size(2 * (batch + 1));
    check_failure(Failure::Batch,
                  "Incomplete binary STL batch starting at byte " +
                      std::to_string(84 + 50 * (batch + 1)));
  } else {
    check_size(1); // All but the last shard are empty.
  }
  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
    std::filesystem::remove(path);
    std::filesystem::remove(path + ".ascii");
    std::filesystem::remove(path + ".truncated");
  }
  amrex::Finalize();
  MPI_Finalize();
}
