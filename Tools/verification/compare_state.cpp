// Offline verifier for a pair of completed HDF5 checkpoints. Compare the
// stored bytes, including boundary slots, without interpreting AA parity.
#include "ArchiveDigest.H"
#include "../../Source/CaseIO/Subfiling.H"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
// One comparison per process. Capture close errors without throwing during
// unwinding or skipping the remaining handles and MPI_Finalize.
bool close_failed = false;

template <herr_t (*Close)(hid_t)> class Handle {
public:
  explicit Handle(hid_t id) : m_id(id) {
    if (id < 0)
      throw std::runtime_error("Cannot open HDF5 object");
  }
  Handle(Handle const&) = delete;
  Handle& operator=(Handle const&) = delete;
  ~Handle() { close_failed |= Close(m_id) < 0; }
  operator hid_t() const { return m_id; }

private:
  hid_t m_id;
};

hsize_t Length(hid_t data, hid_t expected_type) {
  Handle<H5Tclose> type(H5Dget_type(data));
  Handle<H5Sclose> space(H5Dget_space(data));
  hsize_t size = 0;
  if (H5Tequal(type, expected_type) <= 0 ||
      H5Sget_simple_extent_ndims(space) != 1 ||
      H5Sget_simple_extent_dims(space, &size, nullptr) < 0 || size == 0)
    throw std::runtime_error("Unexpected type or shape in checkpoint");
  return size;
}

void Read(hid_t data, hid_t type, hsize_t offset, hsize_t count, void* buffer) {
  Handle<H5Sclose> file_space(H5Dget_space(data));
  Handle<H5Sclose> memory(H5Screate_simple(1, &count, nullptr));
  if (H5Sselect_hyperslab(file_space, H5S_SELECT_SET, &offset, nullptr, &count,
                          nullptr) < 0 ||
      H5Dread(data, type, memory, file_space, H5P_DEFAULT, buffer) < 0)
    throw std::runtime_error("Cannot read checkpoint slice");
}

using Word = std::uint64_t;
using Row = std::array<Word, 6>;
using lbm3d::test::ArchiveDigest;

Word ParseIdentity(std::string const& value) {
  Word identity = 0;
  auto const end = value.data() + value.size();
  auto result = std::from_chars(value.data(), end, identity);
  if (result.ec != std::errc{} || result.ptr != end)
    throw std::runtime_error("Invalid checkpoint identity");
  return identity;
}

// Logical box IDs are stable, physical offsets depend on the writer's MPI map.
std::vector<Row> ReadIndex(hid_t file, hsize_t elements, Word identity) {
  Handle<H5Dclose> index(H5Dopen2(file, "Index", H5P_DEFAULT));
  auto const count = Length(index, H5T_STD_U64LE);
  if (count % 6 != 0 || count / 6 > elements)
    throw std::runtime_error("Invalid block count");
  std::vector<Row> rows(count / 6);
  Read(index, H5T_NATIVE_UINT64, 0, count, rows.data());
  std::vector<std::pair<Word, Word>> spans;
  for (std::size_t box = 0; box < rows.size(); ++box) {
    auto const& row = rows[box];
    if (row[0] != box + 1 || row[1] != 0 || row[3] == 0 || row[2] % 4 ||
        row[3] % 4 || ArchiveDigest(row.data(), 5 * sizeof(Word)) != row[5])
      throw std::runtime_error("Invalid index for box " + std::to_string(box));
    identity ^= row[5];
    spans.emplace_back(row[2] / 4, row[3] / 4);
  }
  std::sort(spans.begin(), spans.end());
  Word cursor = 0;
  for (auto const& [start, size] : spans) {
    if (start != cursor || size > elements - cursor)
      throw std::runtime_error("Gap, overlap or overrun in checkpoint");
    cursor += size;
  }
  if (identity || cursor != elements)
    throw std::runtime_error("Checkpoint identity or length mismatch");
  return rows;
}

std::string Compare(hid_t reference, hid_t candidate, Word first_id,
                    Word second_id) {
  Handle<H5Dclose> first(H5Dopen2(reference, "AA", H5P_DEFAULT));
  Handle<H5Dclose> second(H5Dopen2(candidate, "AA", H5P_DEFAULT));
  auto const size = Length(first, H5T_IEEE_F32LE);
  if (size != Length(second, H5T_IEEE_F32LE))
    throw std::runtime_error("AA length mismatch");
  auto const left_index = ReadIndex(reference, size, first_id);
  auto const right_index = ReadIndex(candidate, size, second_id);
  if (left_index.size() != right_index.size())
    throw std::runtime_error("Box count mismatch");
  constexpr Word capacity = 1 << 18;
  std::vector<unsigned char> left(capacity * 4), right(capacity * 4);
  for (std::size_t box = 0; box < left_index.size(); ++box) {
    auto const& a = left_index[box];
    auto const& b = right_index[box];
    if (a[3] != b[3])
      throw std::runtime_error("AA length mismatch at box " +
                               std::to_string(box));
    Word hash = 14695981039346656037ULL;
    for (Word start = 0; start < a[3] / 4;) {
      Word const count = std::min(capacity, a[3] / 4 - start);
      Read(first, H5T_IEEE_F32LE, a[2] / 4 + start, count, left.data());
      Read(second, H5T_IEEE_F32LE, b[2] / 4 + start, count, right.data());
      auto end = left.begin() + count * 4;
      auto mismatch = std::mismatch(left.begin(), end, right.begin()).first;
      if (mismatch != end)
        throw std::runtime_error(
            "AA mismatch at box " + std::to_string(box) + " element " +
            std::to_string(start + (mismatch - left.begin()) / 4));
      hash = ArchiveDigest(left.data(), count * 4, hash);
      start += count;
    }
    if (hash != a[4] || hash != b[4])
      throw std::runtime_error("AA checksum mismatch at box " +
                               std::to_string(box));
  }
  return "AA identical boxes=" + std::to_string(left_index.size()) +
         " elements=" + std::to_string(size);
}
} // namespace

int main(int argc, char** argv) {
  if (argc != 5) {
    std::cerr << "Expected two State.h5 files and their level identities\n";
    return 2;
  }
  int provided = MPI_THREAD_SINGLE;
  if (MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided) !=
      MPI_SUCCESS)
    return 1;
  std::string summary;
  try {
    namespace io = lbm3d::archive_io;
    auto open = [](char const* path, lbm3d::case_io::Driver driver) {
      Handle<H5Pclose> access(H5Pcreate(H5P_FILE_ACCESS));
      if (!io::Ready(path, driver) ||
          !io::Configure(access, MPI_COMM_SELF, driver))
        throw std::runtime_error(
            std::string("Incomplete or unsupported checkpoint: ") + path);
      return Handle<H5Fclose>(H5Fopen(path, H5F_ACC_RDONLY, access));
    };
    auto const left = io::Detect(argv[1]);
    auto const right = io::Detect(argv[2]);
    auto first = open(argv[1], left);
    auto second = open(argv[2], right);
    if (!io::Identify(first, left, false, MPI_COMM_SELF) ||
        !io::Identify(second, right, false, MPI_COMM_SELF))
      throw std::runtime_error("Checkpoint storage identity mismatch");
    summary =
        Compare(first, second, ParseIdentity(argv[3]), ParseIdentity(argv[4]));
  } catch (std::exception const& error) {
    std::cerr << error.what() << '\n';
  }
  if (close_failed)
    std::cerr << "Cannot close checkpoint HDF5 object\n";
  if (MPI_Finalize() != MPI_SUCCESS) {
    std::cerr << "MPI_Finalize failed\n";
    return 1;
  }
  if (summary.empty() || close_failed)
    return 1;
  std::cout << summary << '\n';
  return 0;
}
