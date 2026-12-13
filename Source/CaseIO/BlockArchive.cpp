#include "BlockArchive.H"
#include "StateFile.H"
#include <AMReX_NFiles.H>
#include <array>
#include <climits>
#include <fstream>
#include <stdexcept>

namespace lbm3d::case_io {
namespace {
// id+1, file number, byte offset, byte count, payload digest, index digest.
using Entry = std::array<std::uint64_t, 6>;
static_assert(sizeof(Entry) == 48);
std::uint64_t IndexDigest(Entry const& e) {
  return Digest(reinterpret_cast<char const*>(e.data()), 40);
}
Entry ReadEntry(std::string const& path, int id, std::uint64_t expected_bytes) {
  std::ifstream index(path + "/Index", std::ios::binary);
  Entry e{};
  index.seekg(std::streamoff(id) * sizeof(Entry));
  index.read(reinterpret_cast<char*>(e.data()), sizeof(Entry));
  if (!index || id < 0 || e[0] != std::uint64_t(id) + 1 || e[1] > INT_MAX ||
      !e[3] || IndexDigest(e) != e[5] ||
      (expected_bytes && expected_bytes != e[3]))
    throw std::runtime_error("Invalid archive index " + path + " box " +
                             std::to_string(id));
  return e;
}
} // namespace
std::uint64_t Digest(char const* data, std::size_t size, std::uint64_t seed) {
  for (std::size_t i = 0; i < size; ++i)
    seed = (seed ^ static_cast<unsigned char>(data[i])) * 1099511628211ULL;
  return seed;
}
std::string ReadLegacyBlock(std::string const& path, int id,
                            std::uint64_t expected_bytes) {
  auto e = ReadEntry(path, id, expected_bytes);
  std::ifstream file(amrex::NFilesIter::FileName(int(e[1]), path + "/Data_"),
                     std::ios::binary | std::ios::ate);
  auto end = file.tellg();
  if (end < 0 || e[2] > std::uint64_t(end) || e[3] > std::uint64_t(end) - e[2])
    throw std::runtime_error("Missing or truncated archive " + path);
  std::string data(e[3], '\0');
  file.seekg(e[2]);
  file.read(data.data(), data.size());
  if (!file || Digest(data.data(), data.size()) != e[4])
    throw std::runtime_error("Invalid archive checksum " + path + " box " +
                             std::to_string(id));
  return data;
}

void ReadStateArchive(
    StateStorage storage, StateDriver driver, std::uint64_t identity,
    std::string const& path, amrex::FabArrayBase const& layout,
    BlockBytes const& bytes,
    std::function<void(int, std::string const&)> const& decode) {
  if (driver != StateDriver::Hdf5V1) {
    Hdf5Archive(storage, driver, path, layout, bytes, {}, decode, identity);
    return;
  }
  ReadHdf5V1(storage, path,
             [&](MPI_Offset size, StateTransfer const& transfer) {
               for (int id : layout.IndexArray()) {
                 auto e = ReadEntry(path, id, bytes(id));
                 if (e[1] != 0 || e[2] > std::uint64_t(size) ||
                     e[3] > std::uint64_t(size) - e[2])
                   throw std::runtime_error("Truncated AA archive " + path);
                 std::string data(e[3], '\0');
                 transfer(e[2], data);
                 if (Digest(data.data(), data.size()) != e[4])
                   throw std::runtime_error("Invalid archive checksum " + path);
                 decode(id, data);
               }
             });
}
} // namespace lbm3d::case_io
