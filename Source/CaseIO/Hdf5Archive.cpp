#include <ArchiveCollectives.H>
#include <OwnedBoxes.H>
#include "BlockArchive.H"
#include "RecordView.H"
#include <AMReX_BLProfiler.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_PODVector.H>
#ifndef AMREX_USE_GPU
#include <AMReX_Scan.H>
#endif
#include "Subfiling.H"
#include "Subfiles.H"
#include <algorithm>
#include <array>
#include <climits>
#include <cerrno>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <sys/resource.h>
#include <vector>
#include <filesystem>
#include <fstream>
#include <future>
#include <AMReX_Gpu.H>

namespace lbm3d::case_io {
namespace {
namespace mpi = amrex::ParallelDescriptor;
using Word = std::uint64_t;
// One entry per owned box. Index rows are in global box order. AA ranges
// are in writer rank order and can be non-contiguous after repartitioning.
using Entry = std::array<Word, 6>;
static_assert(sizeof(Entry) == 48);
constexpr Word batch_bytes = 32 * 1024 * 1024;
constexpr std::size_t batch_boxes = 1024;

// Bounded writeback hint for synchronous checkpoints. Only the rank
// responsible for syncing a shard can hold it, at most one fd per rank.
// Submission may block. Persist still performs the final fsync.
struct ShardWriteback {
  int fd = -1;
  bool active = false;
  ShardWriteback() = default;
  ShardWriteback(ShardWriteback const&) = delete;
  ShardWriteback& operator=(ShardWriteback const&) = delete;
  ~ShardWriteback() { Close(); }
  bool Close() {
    int old = fd;
    fd = -1;
    return old < 0 || ::close(old) == 0;
  }
  void Start(std::string const& name) {
#ifdef SYNC_FILE_RANGE_WRITE
    subfiling::Files files;
    int rank = mpi::MyProc();
    if (files.Load(name, rank, mpi::NProcs()) &&
        std::size_t(rank) < files.shards.size()) {
      fd = ::open(files.shards[rank].c_str(), O_RDWR | O_NOFOLLOW | O_CLOEXEC);
      active = fd >= 0;
    }
#else
    (void)name;
#endif
  }
  bool Submit() {
#ifdef SYNC_FILE_RANGE_WRITE
    if (::sync_file_range(fd, 0, 0, SYNC_FILE_RANGE_WRITE)) {
      active = false;
      return errno == EINVAL || errno == ENOSYS || errno == EOPNOTSUPP;
    }
#endif
    return true;
  }
};

void Require(bool ok, std::string const& name) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      ok, "Invalid or unavailable parallel HDF5 checkpoint or package " + name);
}

// Each 32-bit column sums exactly in an AMReX Long for at most INT_MAX
// ranks. Check the carry before combining the words into a file offset.
Word GlobalArchiveBytes(Word local, std::string const& name) {
  constexpr Word mask = 0xffffffffU;
  amrex::Long parts[]{static_cast<amrex::Long>(local >> 32),
                      static_cast<amrex::Long>(local & mask)};
  mpi::ReduceLongSum(parts, 2);
  Word const high = parts[0] + (parts[1] >> 32);
  Require(high <= mask, name);
  return (high << 32) | (parts[1] & mask);
}

// Only rank lengths go to the I/O rank. The validated total bounds every
// prefix, including empty ranks. Keep the communicator's original rank order.
Word ArchiveOffset(Word local, Word total) {
  Word offset = 0;
#ifdef AMREX_USE_GPU
  // The GPU scan cannot consume host metadata. Keep the checkpoint path.
  BL_MPI_REQUIRE(MPI_Exscan(&local, &offset, 1, MPI_UINT64_T, MPI_SUM,
                            mpi::Communicator()));
  if (mpi::MyProc() == 0)
    offset = 0;
  static_cast<void>(total);
#else
  if (mpi::NProcs() == 1)
    return 0;
  int const root = mpi::IOProcessorNumber();
  amrex::PODVector<Word> counts, offsets;
  if (mpi::IOProcessor()) {
    try {
      counts.resize(mpi::NProcs(), amrex::GrowthStrategy::Exact);
      offsets.resize(mpi::NProcs(), amrex::GrowthStrategy::Exact);
    } catch (std::bad_alloc const&) {
      amrex::Abort("Insufficient memory for HDF5 rank offsets.");
    }
  }
  mpi::Gather(&local, 1, counts.data(), 1, root);
  if (mpi::IOProcessor()) {
    auto const sum =
        amrex::Scan::ExclusiveSum(mpi::NProcs(), counts.data(), offsets.data());
    AMREX_ALWAYS_ASSERT(sum == total);
  }
  mpi::Scatter(&offset, 1, offsets.data(), 1, root);
#endif
  return offset;
}

// Reject a known single-file overflow before even creating the archive.
// HDF5 metadata and filesystem quotas still require checking actual I/O.
bool FitsMpioFile(Word payload, Word boxes, bool field) {
  struct rlimit limit{};
  if (::getrlimit(RLIMIT_FSIZE, &limit))
    return false;
  Word maximum = std::numeric_limits<MPI_Offset>::max();
  if (limit.rlim_cur != RLIM_INFINITY)
    maximum = std::min<Word>(maximum, limit.rlim_cur);
  Word const index = sizeof(Entry) * (field ? 2 : 1);
  return maximum >= archive_io::user_block &&
         payload <= maximum - archive_io::user_block &&
         boxes <= (maximum - archive_io::user_block - payload) / index;
}

void RequireAll(bool ok, std::string const& name) {
  int failed = !ok;
  mpi::ReduceIntMax(failed);
  Require(!failed, name);
}

hid_t Open(std::string const& name, bool write, Driver driver, bool state,
           MPI_Comm comm = mpi::Communicator()) {
  // A single-box reader can run before Complete exists, without peers.
  bool const local = comm == MPI_COMM_SELF;
  auto check = [&](bool ok) {
    if (local)
      Require(ok, name);
    else
      RequireAll(ok, name);
  };
  auto access = H5Pcreate(H5P_FILE_ACCESS);
  if (write && !state) {
    // Prepare both lists locally and agree on a single driver before
    // HDF5 can duplicate the communicator. Even empty ranks participate.
    bool const mpio = driver == Driver::Mpio;
    hid_t props = mpio ? H5Pcreate(H5P_FILE_CREATE) : H5P_DEFAULT;
    bool const ready =
        access >= 0 && archive_io::Available(driver) &&
        (!mpio ||
         (props >= 0 && H5Pset_userblock(props, archive_io::user_block) >= 0));
    int flags[]{int(!ready), int(mpio), int(!mpio)};
    mpi::ReduceIntMax(flags, 3);
    bool ok = !flags[0] && !(flags[1] && flags[2]);
    if (ok) {
      ok = mpio ? H5Pset_fapl_mpio(access, comm, MPI_INFO_NULL) >= 0
                : archive_io::Configure(access, comm, driver);
    }
    int failed = !ok;
    mpi::ReduceIntMax(failed);
    if (failed) {
      if (props > 0)
        H5Pclose(props);
      if (access >= 0)
        H5Pclose(access);
      throw std::runtime_error("Cannot configure HDF5 MPIO or Subfiling: " +
                               name);
    }
    auto file = H5Fcreate(name.c_str(), H5F_ACC_EXCL, props, access);
    ok = H5Pclose(access) >= 0 && file >= 0;
    if (mpio)
      ok &= H5Pclose(props) >= 0;
    check(ok);
    if (mpio)
      check(archive_io::IdentifyWith(file, driver, true, [](bool value) {
        int error = !value;
        mpi::ReduceIntMax(error);
        return !error;
      }));
    return file;
  }
  // Block layout was already identified locally or broadcast with Identity.
  // The checkpoint driver comes from Header and still needs a physical check.
  check(access >= 0 && (write || (!local && !mpi::IOProcessor()) ||
                        (!state && driver == Driver::Mpio) ||
                        archive_io::Ready(name, driver)));
  check(archive_io::Configure(access, comm, driver));
  auto file = write ? archive_io::Create(name.c_str(), H5F_ACC_EXCL, access,
                                         driver, comm)
                    : H5Fopen(name.c_str(), H5F_ACC_RDONLY, access);
  check(H5Pclose(access) >= 0 && file >= 0);
  check(archive_io::Identify(file, driver, write, comm));
  return file;
}

hid_t Dataset(hid_t file, char const* key, hid_t type, hsize_t length,
              bool write, std::string const& name) {
  if (write) {
    auto space = H5Screate_simple(1, &length, nullptr);
    auto create = H5Pcreate(H5P_DATASET_CREATE);
    Require(space >= 0 && create >= 0 &&
                H5Pset_fill_time(create, H5D_FILL_TIME_NEVER) >= 0,
            name);
    auto dataset =
        H5Dcreate2(file, key, type, space, H5P_DEFAULT, create, H5P_DEFAULT);
    Require(dataset >= 0 && H5Pclose(create) >= 0 && H5Sclose(space) >= 0,
            name);
    return dataset;
  }
  auto dataset = H5Dopen2(file, key, H5P_DEFAULT);
  Require(dataset >= 0, name);
  auto space = H5Dget_space(dataset);
  auto stored = H5Dget_type(dataset);
  hsize_t actual = 0;
  Require(space >= 0 && stored >= 0 && H5Tequal(type, stored) > 0 &&
              H5Sget_simple_extent_ndims(space) == 1 &&
              H5Sget_simple_extent_dims(space, &actual, nullptr) == 1 &&
              actual == length && H5Tclose(stored) >= 0 && H5Sclose(space) >= 0,
          name);
  return dataset;
}

// Both drivers use independent transfers. Empty ranks join metadata and
// close operations but do not issue unmatched payload calls.
struct Transfers {
  hid_t dxpl;
  int failed = 0;
  int calls = 0;
  Word peak = 0;
  std::string name;

  void Move(hid_t dataset, hid_t type, hid_t space, hsize_t count, void* data,
            bool write) {
    if (!count)
      return;
    hid_t memory = H5Screate_simple(1, &count, nullptr);
    Require(memory >= 0, name);
    auto status = write ? H5Dwrite(dataset, type, memory, space, dxpl, data)
                        : H5Dread(dataset, type, memory, space, dxpl, data);
    failed |= status < 0;
    ++calls;
    failed |= H5Sclose(memory) < 0;
  }

  void Index(hid_t dataset, std::vector<Entry>& entries, bool write,
             amrex::BoxArray const* boxes = nullptr, hid_t index = -1,
             bool verify_lengths = false) {
    auto rounds = (entries.size() + batch_boxes - 1) / batch_boxes;
    auto space = H5Dget_space(dataset);
    Require(space >= 0, name);
    std::vector<Word> expected;
    if (verify_lengths)
      expected.reserve(std::min(entries.size(), batch_boxes));
    for (int round = 0; !failed && round < rounds; ++round) {
      auto first = std::min(entries.size(), round * batch_boxes);
      auto end = std::min(entries.size(), first + batch_boxes);
      Require(H5Sselect_none(space) >= 0, name);
      for (auto i = first; i < end;) {
        auto j = i + 1;
        while (j < end && entries[j][0] == entries[j - 1][0] + 1)
          ++j;
        hsize_t start = (entries[i][0] - 1) * 6, count = (j - i) * 6;
        Require(H5Sselect_hyperslab(space, H5S_SELECT_OR, &start, nullptr,
                                    &count, nullptr) >= 0,
                name);
        i = j;
      }
      if (boxes) {
        // The six signed bounds use the same global row selection as Index.
        std::vector<std::int64_t> bounds((end - first) * 6);
        auto check = [&](bool fill) {
          for (auto i = first; i < end; ++i) {
            auto const& box = (*boxes)[static_cast<int>(entries[i][0] - 1)];
            for (int component = 0; component < 6; ++component) {
              auto expected = component < 3 ? box.smallEnd(component)
                                            : box.bigEnd(component - 3);
              auto& value = bounds[(i - first) * 6 + component];
              if (fill)
                value = expected;
              else
                failed |= value != expected;
            }
          }
        };
        if (write)
          check(true);
        Move(dataset, H5T_NATIVE_INT64, space, bounds.size(), bounds.data(),
             write);
        if (!write && !failed)
          check(false);
        if (write || failed)
          continue;
      }
      // On reads the shape and selection of Boxes and Index are identical.
      // Preserve independently computed lengths only for the current batch.
      if (verify_lengths) {
        expected.clear();
        for (auto i = first; i < end; ++i)
          expected.push_back(entries[i][3]);
      }
      Move(boxes ? index : dataset, H5T_NATIVE_UINT64, space, (end - first) * 6,
           entries[first].data(), write);
      if (verify_lengths)
        for (auto i = first; i < end; ++i)
          failed |= entries[i][3] != expected[i - first];
    }
    failed |= H5Sclose(space) < 0;
  }
};

Word Identity(std::vector<Entry> const& entries) {
  Word local = 0;
  for (auto const& row : entries)
    local ^= row[5];
  return case_io::GlobalXor(local);
}

Word Checksum(Entry const& row) {
  return Digest(reinterpret_cast<char const*>(row.data()), 5 * sizeof(Word));
}
} // namespace

bool TryCreateArchiveDirectory(std::string const& path) {
  int failed = 0;
  if (mpi::IOProcessor()) {
    std::error_code ec;
    failed = !std::filesystem::create_directory(path, ec);
  }
  mpi::ReduceIntMax(failed);
  return !failed;
}

Driver BlockArchiveDriver(std::string const& name, bool verify_marker) {
  auto const driver = archive_io::Detect(name);
  if (driver == Driver::Subfiling)
    Require(archive_io::Ready(name, driver), name);
  else if (verify_marker) {
    auto file = Open(name, false, driver, false, MPI_COMM_SELF);
    Require(H5Fclose(file) >= 0, name);
  }
  return driver;
}

namespace {
using Encode = std::function<std::string(int)>;
using Decode = std::function<void(int, std::string const&)>;
enum class Payload { State, Field, Records };

// The field owns immutable host storage throughout this blocking transfer.
// Cache only the preceding local FAB, even across batch boundaries.
struct FieldBatch {
  std::span<char const> previous;
  Word digest = 0;

  void Copy(amrex::MultiFab const& field, int id, Entry& row, Word skip,
            Word count, char* target) {
    auto const* src = reinterpret_cast<char const*>(field[id].dataPtr());
    if (!skip) {
      if (previous.size() != row[3] ||
          std::memcmp(previous.data(), src, row[3]) != 0)
        digest = Digest(src, row[3]);
      previous = {src, row[3]};
      row[4] = digest;
      row[5] = Checksum(row);
    }
    std::memcpy(target, src + skip, count);
  }
};

Word TransferArchive(std::string const& path, Payload kind, hid_t type,
                     amrex::DistributionMapping const& mapping,
                     amrex::Vector<int> const& ids, BlockBytes const& bytes,
                     Encode const& encode, Decode const& decode, Word identity,
                     amrex::MultiFab const* field = nullptr,
                     StatePacking const* packing = nullptr,
                     RecordView const& view = {},
                     RecordBatch batch = RecordBatch::Standard,
                     Driver state_driver = Driver::Mpio,
                     std::span<Word const> lengths = {}) {
  BL_PROFILE("LBM.Hdf5Archive");
  bool const write_field = field && !decode && !view;
  bool write = write_field || packing || static_cast<bool>(encode);
  bool state = kind == Payload::State;
  auto name = path + (state ? "/State.h5" : "/Blocks.h5");
  char const* key = state                    ? "AA"
                    : kind == Payload::Field ? "Values"
                                             : "Records";
  auto const start_time = mpi::second();
  auto width = H5Tget_size(type);
  Require(width > 0, name);
  Word total = 0;
  Driver driver;
  if (state)
    driver = state_driver;
  else if (write)
    driver = OutputDriver();
  else {
    // Share the physical layout with Identity, independently of output options.
    std::array<Word, 5> info{};
    if (mpi::IOProcessor()) {
      std::ifstream header(path + "/Identity");
      std::string version, stored_key;
      if ((header >> version >> stored_key >> info[1] >> info[2] >> info[3]) &&
          version == "LBM3D_HDF5_1" && stored_key == key) {
        info[0] = 1;
        info[4] = static_cast<Word>(archive_io::Detect(name));
      }
    }
    mpi::Bcast(info.data(), int(info.size()), mpi::IOProcessorNumber());
    total = info[2];
    identity = info[3];
    Require(info[0] && info[1] == mapping.size() && total > 0 &&
                total % width == 0,
            name);
    driver = static_cast<Driver>(info[4]);
  }

  std::vector<Entry> rows;
  rows.reserve(ids.size());
  Word local = 0, offset = 0;
  // The record writer measured lengths in this exact local AMReX order.
  bool const sized_records = write && kind == Payload::Records;
  if (sized_records)
    Require(lengths.size() == ids.size(), name);
  for (int id : ids) {
    auto length =
        sized_records ? lengths[rows.size()] : (bytes ? bytes(id) : width);
    Require(length > 0 && length % width == 0 &&
                length <= std::numeric_limits<Word>::max() - local,
            name);
    rows.push_back({Word(id) + 1, 0, local, length, 0, 0});
    local += length;
  }
  if (state || write)
    total = GlobalArchiveBytes(local, name);
  Require(total > 0 && total <= std::numeric_limits<MPI_Offset>::max(), name);
  if (write) {
    offset = ArchiveOffset(local, total);
    Require(offset <= total && local <= total - offset, name);
    for (auto& row : rows)
      row[2] += offset;
  }
  if (write && !state) {
    int overflow = driver == Driver::Mpio &&
                   !FitsMpioFile(total, mapping.size(), field != nullptr);
    mpi::ReduceIntMax(overflow);
    if (overflow)
      throw std::runtime_error("HDF5 MPIO file size limit: " + name);
  }
  auto file = Open(name, write, driver, state);
  if (write && (state || driver == Driver::Subfiling))
    RequireAll(archive_io::FitsLimit(name, total, driver),
               "HDF5 file size limit: " + name);
  auto index = Dataset(file, "Index", H5T_NATIVE_UINT64,
                       Word(mapping.size()) * 6, write, name);
  auto data = Dataset(file, key, type, total / width, write, name);
  auto dxpl = H5Pcreate(H5P_DATASET_XFER);
  Require(dxpl >= 0, name);
  if (driver == Driver::Mpio)
    Require(H5Pset_dxpl_mpio(dxpl, H5FD_MPIO_INDEPENDENT) >= 0, name);
  Transfers io{dxpl, 0, 0, 0, name};
  bool const mpio_package = write && !state && driver == Driver::Mpio;
  auto close_dataset = [&](hid_t dataset, char const* label) {
    if (H5Dclose(dataset) >= 0)
      return;
    amrex::Abort("HDF5 dataset close failed for " + name + "/" + label);
  };
  if (field) {
    auto bounds = Dataset(file, "Boxes", H5T_NATIVE_INT64,
                          Word(mapping.size()) * 6, write, name);
    io.Index(bounds, rows, write, &field->boxArray(), index,
             !write && bool(bytes));
    close_dataset(bounds, "Boxes");
  }
  if (!write) {
    if (!field)
      io.Index(index, rows, false, nullptr, -1, bool(bytes));
    Word const expected_local = local;
    local = 0;
    std::size_t pos = 0;
    for (int id : ids) {
      auto const& row = rows[pos++];
      if (row[0] != Word(id) + 1 || row[1] != 0 || row[2] % width ||
          row[2] > total || !row[3] || row[3] % width ||
          row[3] > total - row[2] || row[5] != Checksum(row))
        io.failed = 1;
      if (row[3] > total - local)
        io.failed = 1;
      else
        local += row[3];
    }
    if (bytes)
      io.failed |= expected_local != local;
    // State totals were already reduced from the expected local lengths.
    // Other archives still need the check against the file header.
    if (!state || !bytes) {
      io.failed |= GlobalArchiveBytes(local, name) != total;
    }
    mpi::ReduceIntMax(io.failed);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !io.failed && Identity(rows) == identity,
        "Incompatible or incomplete checkpoint: invalid HDF5 Index " + name);
    // File selections are visited in increasing offset order by HDF5.
    std::sort(rows.begin(), rows.end(),
              [](Entry const& a, Entry const& b) { return a[2] < b[2]; });
  }

  // Bound the staging buffer even when a single FAB exceeds one batch.
  std::vector<std::pair<std::size_t, Word>> batches;
  Word const group_limit =
      batch == RecordBatch::SurfaceSupport ? 1024 * 1024 : batch_bytes;
  Word staging_bytes = 0;
  for (std::size_t i = 0; i < rows.size();) {
    auto first = i;
    Word length = 0;
    while (i < rows.size() && i - first < batch_boxes &&
           rows[i][3] <= group_limit - length)
      length += rows[i++][3];
    if (i == first) {
      if (write_field)
        staging_bytes = batch_bytes;
      for (Word begin = 0; begin < rows[i][3]; begin += batch_bytes)
        batches.emplace_back(i, begin);
      ++i;
    } else {
      batches.emplace_back(first, 0);
      if (write_field || i - first > 1)
        staging_bytes = std::max(staging_bytes, length);
    }
  }
  // For contiguous AA writes, share a short tail with its predecessor.
  // Move whole blocks only when the larger payload strictly decreases.
  // Never split a block, add a transfer or disturb oversized block rounds.
  if (packing) {
    staging_bytes = 0;
    auto offset_of = [&](std::size_t i) {
      return i == rows.size() ? offset + local : rows[i][2];
    };
    auto end = rows.size();
    for (auto i = batches.size(); i > 0; --i) {
      auto& first = batches[i - 1].first;
      if (rows[first][3] <= batch_bytes) {
        if (i > 1) {
          auto prev = batches[i - 2].first;
          while (first > prev + 1 && end - first < batch_boxes &&
                 offset_of(end) - offset_of(first - 1) <
                     offset_of(first) - offset_of(prev))
            --first;
        }
        staging_bytes =
            std::max(staging_bytes, offset_of(end) - offset_of(first));
      }
      end = first;
    }
  }
  Require(batches.size() <= INT_MAX, name);
  int rounds = static_cast<int>(batches.size());
  auto space = H5Dget_space(data);
  Require(space >= 0, name);
  // One bounded host allocation. Each byte is supplied by HDF5 or the
  // producer before use. Packed state retains its caller-owned scratch.
  amrex::PODVector<char> temporary;
  std::span<char> buffer;
  if (!packing) {
    temporary.resize(staging_bytes, amrex::GrowthStrategy::Exact);
    buffer = {temporary.data(), temporary.size()};
  } else {
    auto& scratch = packing->scratch;
    if (scratch.size() < staging_bytes) {
      if (scratch.capacity() < staging_bytes)
        std::vector<char>().swap(scratch);
      scratch.resize(staging_bytes);
    }
    buffer = scratch;
  }
  ShardWriteback writeback;
  if (driver == Driver::Subfiling && packing && packing->writeback &&
      !packing->persistence)
    writeback.Start(name);
  std::string block;
  FieldBatch field_batch;
  // Payload transfers are independent. Stop locally on the first error,
  // but keep the metadata, identity and close sequence common to all ranks.
  for (int round = 0; !io.failed && round < rounds; ++round) {
    Require(H5Sselect_none(space) >= 0, name);
    auto [first, skip] = batches[round];
    std::size_t end =
        round + 1 < batches.size() ? batches[round + 1].first : rows.size();
    if (end == first)
      ++end;
    Word length = 0;
    for (auto i = first; i < end;) {
      auto j = i + 1;
      while (j < end && rows[j][2] == rows[j - 1][2] + rows[j - 1][3])
        ++j;
      hsize_t start = (rows[i][2] + skip) / width;
      auto span = std::min(batch_bytes,
                           rows[j - 1][2] + rows[j - 1][3] - rows[i][2] - skip);
      hsize_t count = span / width;
      Require(H5Sselect_hyperslab(space, H5S_SELECT_OR, &start, nullptr, &count,
                                  nullptr) >= 0,
              name);
      length += span;
      i = j;
    }
    Require(length <= batch_bytes &&
                H5Sget_select_npoints(space) == length / width,
            name);
    // Legacy callbacks and oversized AA blocks own contiguous block storage.
    // Other packed blocks go directly into the writer's reusable batch.
    bool const direct = !write_field && end == first + 1 &&
                        (!packing || rows[first][3] > batch_bytes);
    if (!direct)
      Require(length <= buffer.size(), name);
    io.peak = std::max(io.peak, length);
    if (!write && !direct) {
      io.Move(data, type, space, length / width, buffer.data(), false);
      if (io.failed)
        break;
    }
    Word cursor = 0;
    try {
      for (auto i = first; i < end; ++i) {
        auto& row = rows[i];
        int id = static_cast<int>(row[0] - 1);
        auto count = std::min(batch_bytes, row[3] - skip);
        if (write_field) {
          field_batch.Copy(*field, id, row, skip, count,
                           buffer.data() + cursor);
        } else if (packing && !direct) {
          auto target = buffer.subspan(cursor, count);
          packing->fill(id, target);
          row[4] = Digest(target.data(), target.size());
          row[5] = Checksum(row);
        } else if (write) {
          if (!skip) {
            if (packing) {
              block.resize(row[3]);
              packing->fill(id, block);
            } else
              block = encode(id);
            if (block.size() != row[3])
              throw std::runtime_error("archive block size changed");
            row[4] = Digest(block.data(), block.size());
            row[5] = Checksum(row);
          }
          if (block.size() != row[3])
            throw std::runtime_error("Incomplete archive block");
          if (direct)
            io.Move(data, type, space, count / width, block.data() + skip,
                    true);
          else
            std::memcpy(buffer.data() + cursor, block.data(), count);
        } else {
          std::string_view record;
          if (view && !direct) {
            record = {buffer.data() + cursor, count};
          } else {
            if (!skip)
              block.resize(row[3]);
            if (block.size() != row[3])
              throw std::runtime_error("Incomplete archive block");
            if (direct) {
              io.Move(data, type, space, count / width, block.data() + skip,
                      false);
              if (io.failed)
                break;
            } else
              std::memcpy(block.data() + skip, buffer.data() + cursor, count);
            record = block;
          }
          if (skip + count == row[3]) {
            if (Digest(record.data(), record.size()) != row[4])
              throw std::runtime_error("Invalid archive checksum " + name);
            if (view)
              view(id, record);
            else
              decode(id, block);
          }
        }
        cursor += count;
      }
    } catch (std::exception const& error) {
      amrex::AllPrint() << error.what() << '\n';
      io.failed = 1;
    } catch (...) {
      amrex::AllPrint() << "Archive callback failed for " << name << '\n';
      io.failed = 1;
    }
    if (!io.failed && write && !direct)
      io.Move(data, type, space, length / width, buffer.data(), true);
    if (!io.failed && writeback.active && !writeback.Submit())
      io.failed = 1;
  }
  if (write) {
    io.Index(index, rows, true);
    identity = Identity(rows);
  }
  io.failed |= H5Sclose(space) < 0;
  io.failed |= H5Pclose(dxpl) < 0;
  close_dataset(index, "Index");
  close_dataset(data, key);
  // A V24 MPIO file is written once. Its checked final close follows all
  // child closes. A separate flush would force an extra sync per archive.
  // Checkpoint persistence and legacy drivers keep their explicit flush.
  if (write && !mpio_package)
    io.failed |= H5Fflush(file, H5F_SCOPE_GLOBAL) < 0;
  io.failed |= H5Fclose(file) < 0;
  mpi::ReduceIntMax(io.failed);
  if (io.failed)
    throw std::runtime_error("Parallel HDF5 transfer failed for " + name);
  if (write && state) {
    auto persist = [name, driver, rank = mpi::MyProc(), ranks = mpi::NProcs(),
                    held = writeback.fd] {
      return archive_io::Persist(name, rank, ranks, driver, held);
    };
    if (packing && packing->persistence) {
      // No HDF5, MPI, device or borrowed packing state on the worker.
      if (driver == Driver::Mpio && mpi::MyProc() != 0) {
        // Only rank zero syncs the single file. Peers can vote immediately.
        std::promise<bool> done;
        done.set_value(true);
        *packing->persistence = done.get_future();
      } else {
        *packing->persistence =
            std::async(std::launch::async | std::launch::deferred, persist);
      }
    } else {
      int failed = !persist();
      failed |= !writeback.Close();
      mpi::ReduceIntMax(failed);
      Require(!failed, name);
    }
  }
  if (!state) {
    if (write) {
      int failed = 0;
      if (mpi::IOProcessor()) {
        std::ofstream out(path + "/Identity");
        out << "LBM3D_HDF5_1 " << key << " " << mapping.size() << " " << total
            << " " << identity << '\n';
        out.close();
        failed = !out;
      }
      mpi::ReduceIntMax(failed);
      Require(!failed, name);
    }
    return identity;
  }
  // A single packed FAB may span multiple transfer batches. Report its
  // separate payload bound without introducing an additional reduction.
  Word max_block = 0;
  for (auto const& row : rows)
    max_block = std::max(max_block, row[3]);
  Word stats[] = {
      io.peak,
      Word(io.calls),
      Word(rows.size()),
      local,
      max_block,
      Word(packing ? packing->scratch.capacity() : temporary.capacity())};
  Word maxima[6] = {};
  BL_MPI_REQUIRE(MPI_Reduce(stats, maxima, 6, MPI_UINT64_T, MPI_MAX,
                            mpi::IOProcessorNumber(), mpi::Communicator()));
  amrex::Print() << "LBM_HDF5 " << (write ? "write" : "read")
                 << " driver=" << DriverName(driver)
                 << " max_batch_bytes=" << maxima[0]
                 << " max_block_bytes=" << maxima[4]
                 << " max_staging_bytes=" << maxima[5]
                 << " max_calls=" << maxima[1]
                 << " max_local_boxes=" << maxima[2]
                 << " max_local_bytes=" << maxima[3] << " bytes=" << total
                 << " seconds=" << mpi::second() - start_time << '\n';
  return identity;
}

void CreateDirectory(std::string const& path) {
  Require(TryCreateArchiveDirectory(path), path);
}

amrex::Vector<int> Owned(amrex::DistributionMapping const& mapping) {
  amrex::Vector<int> ids;
  for (int id = 0; id < mapping.size(); ++id)
    if (mapping[id] == mpi::MyProc())
      ids.push_back(id);
  return ids;
}

BlockBytes FieldBytes(amrex::MultiFab const& field) {
  AMREX_ALWAYS_ASSERT(field.nGrowVect() == amrex::IntVect(0));
  return [&field](int id) {
    return Word(field.boxArray()[id].numPts()) * field.nComp() *
           sizeof(amrex::Real);
  };
}
} // namespace

void CheckStateArchive(StateStorage storage, std::string const& path,
                       Word boxes, Word minimum_values, Driver driver) {
  auto const name = path + "/State.h5";
  // Preserve the distinct missing-file diagnostic before driver validation.
  int available = 0;
  if (mpi::IOProcessor()) {
    std::error_code error;
    available = std::filesystem::is_regular_file(name, error) &&
                std::filesystem::file_size(name, error) > 0 && !error;
  }
  mpi::Bcast(&available, 1, mpi::IOProcessorNumber());
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(available,
                                   "Missing or empty HDF5 checkpoint " + name);
  auto file = Open(name, false, driver, true);
  auto index =
      Dataset(file, "Index", H5T_NATIVE_UINT64, boxes * 6, false, name);
  Require(H5Dclose(index) >= 0, name);
  // Odd-step off-box links add a variable tail to the valid populations.
  auto aa = H5Dopen2(file, "AA", H5P_DEFAULT);
  Require(aa >= 0, name);
  auto space = H5Dget_space(aa);
  auto stored = H5Dget_type(aa);
  auto type =
      storage == StateStorage::Hdf5Float ? H5T_NATIVE_FLOAT : H5T_NATIVE_DOUBLE;
  hsize_t length = 0;
  Require(space >= 0 && stored >= 0 && H5Tequal(type, stored) > 0 &&
              H5Sget_simple_extent_ndims(space) == 1 &&
              H5Sget_simple_extent_dims(space, &length, nullptr) == 1 &&
              length >= minimum_values && H5Tclose(stored) >= 0 &&
              H5Sclose(space) >= 0 && H5Dclose(aa) >= 0 && H5Fclose(file) >= 0,
          name);
}

namespace {
Word Hdf5Archive(StateStorage storage, Driver driver, std::string const& path,
                 amrex::FabArrayBase const& layout, BlockBytes const& bytes,
                 Encode const& encode, Decode const& decode, Word identity,
                 StatePacking const* packing = nullptr,
                 RecordView const& view = {}) {
  return TransferArchive(
      path, Payload::State,
      storage == StateStorage::Hdf5Float ? H5T_NATIVE_FLOAT : H5T_NATIVE_DOUBLE,
      layout.DistributionMap(), layout.IndexArray(), bytes, encode, decode,
      identity, nullptr, packing, view, RecordBatch::Standard, driver);
}
} // namespace

void ReadStateArchive(StateStorage storage, Word identity,
                      std::string const& path,
                      amrex::FabArrayBase const& layout,
                      BlockBytes const& bytes, Decode const& decode,
                      Driver driver) {
  Hdf5Archive(storage, driver, path, layout, bytes, {}, decode, identity);
}

void ReadStateViews(StateStorage storage, Word identity,
                    std::string const& path, amrex::FabArrayBase const& layout,
                    BlockBytes const& bytes, RecordView const& consume,
                    Driver driver) {
  AMREX_ALWAYS_ASSERT(consume);
  Hdf5Archive(storage, driver, path, layout, bytes, {}, {}, identity, nullptr,
              consume);
}

Word WriteStateArchive(StateStorage storage, std::string const& path,
                       amrex::FabArrayBase const& layout,
                       BlockBytes const& bytes, Encode const& encode,
                       Driver driver) {
  AMREX_ALWAYS_ASSERT(encode);
  CreateDirectory(path);
  return Hdf5Archive(storage, driver, path, layout, bytes, encode, {}, 0);
}

Word WritePackedState(StateStorage storage, std::string const& path,
                      amrex::FabArrayBase const& layout,
                      BlockBytes const& bytes, StatePacking const& packing,
                      Driver driver) {
  AMREX_ALWAYS_ASSERT(packing.fill);
  CreateDirectory(path);
  return Hdf5Archive(storage, driver, path, layout, bytes, {}, {}, 0, &packing);
}

void WriteField(std::string const& path, amrex::MultiFab const& field) {
  CreateDirectory(path);
  AMREX_ALWAYS_ASSERT(field.arena()->isHostAccessible());
  TransferArchive(path, Payload::Field, H5T_NATIVE_DOUBLE,
                  field.DistributionMap(), field.IndexArray(),
                  FieldBytes(field), {}, {}, 0, &field);
}

void ReadField(std::string const& path, amrex::MultiFab& field) {
  // Both copies finish while the verified batch is still borrowed.
  auto copy = [&](int id, std::string_view data) {
    auto* dst = field[id].dataPtr();
    if (field.arena()->isHostAccessible())
      std::memcpy(dst, data.data(), data.size());
    else
      amrex::Gpu::htod_memcpy(dst, data.data(), data.size());
  };
  TransferArchive(path, Payload::Field, H5T_NATIVE_DOUBLE,
                  field.DistributionMap(), field.IndexArray(),
                  FieldBytes(field), {}, {}, 0, &field, nullptr, copy);
}

void WriteArchive(std::string const& path, RecordLayout const& layout,
                  Encode const& encode, unsigned threads) {
  CreateDirectory(path);
  auto const& ids = layout.Ids();
  // Only retain lengths between sizing and packing. Worker threads never call
  // MPI.
  amrex::PODVector<Word> lengths;
  int failed = 0;
  try {
    lengths.reserve(ids.size(), amrex::GrowthStrategy::Exact);
    AMREX_ALWAYS_ASSERT(threads > 0);
    for (std::size_t start = 0; start < ids.size(); start += threads) {
      auto end = std::min(start + threads, std::size_t(ids.size()));
      std::vector<std::future<Word>> batch;
      for (auto i = start + 1; i < end; ++i)
        batch.push_back(std::async(std::launch::async, [&, i]() {
          return Word(encode(ids[i]).size());
        }));
      lengths.push_back(encode(ids[start]).size());
      for (auto& item : batch)
        lengths.push_back(item.get());
    }
  } catch (std::exception const& error) {
    amrex::AllPrint() << error.what() << '\n';
    failed = 1;
  }
  mpi::ReduceIntMax(failed);
  if (failed)
    throw std::runtime_error("Cannot encode " + path);
  TransferArchive(path, Payload::Records, H5T_NATIVE_UCHAR, layout.mapping, ids,
                  {}, encode, {}, 0, nullptr, nullptr, {},
                  RecordBatch::Standard, Driver::Mpio,
                  {lengths.data(), lengths.size()});
}

RecordLayout::RecordLayout(amrex::DistributionMapping const& partition)
    : mapping(partition), owned(Owned(partition)) {}

RecordLayout::RecordLayout(amrex::FabArrayBase const& field)
    : mapping(field.DistributionMap()) {
  auto const* ids = &field.IndexArray();
  int const rank = mpi::MyProc();
  if (std::all_of(ids->begin(), ids->end(),
                  [&](int id) { return mapping[id] == rank; }))
    borrowed = ids;
  else
    grid::ForEachOwnedBox(field, [&](int id) { owned.push_back(id); });
}

void ReadRecordViews(std::string const& path, RecordLayout const& layout,
                     RecordView const& consume, RecordBatch batch) {
  TransferArchive(path, Payload::Records, H5T_NATIVE_UCHAR, layout.mapping,
                  layout.Ids(), {}, {}, {}, 0, nullptr, nullptr, consume,
                  batch);
}

// A surface or slice may request just one local box, with no matching call on
// other ranks. An independent handle cannot join world collectives.
std::string ReadBlock(std::string const& path, int id, Word expected_bytes) {
  auto name = path + "/Blocks.h5";
  auto file = Open(name, false, archive_io::Detect(name), false, MPI_COMM_SELF);
  hsize_t size = 0;
  Require(id >= 0 && H5Fget_filesize(file, &size) >= 0, name);
  auto read = [&](char const* key, hid_t type, hsize_t start, hsize_t count,
                  void* output) {
    auto dataset = H5Dopen2(file, key, H5P_DEFAULT);
    auto space = H5Dget_space(dataset);
    auto memory = H5Screate_simple(1, &count, nullptr);
    auto stored = H5Dget_type(dataset);
    Require(dataset >= 0 && space >= 0 && memory >= 0 &&
                H5Tequal(stored, type) > 0 &&
                H5Sget_simple_extent_ndims(space) == 1 &&
                H5Sselect_hyperslab(space, H5S_SELECT_SET, &start, nullptr,
                                    &count, nullptr) >= 0 &&
                H5Dread(dataset, type, memory, space, H5P_DEFAULT, output) >=
                    0 &&
                H5Tclose(stored) >= 0 && H5Sclose(memory) >= 0 &&
                H5Sclose(space) >= 0 && H5Dclose(dataset) >= 0,
            name);
  };
  Entry row{};
  read("Index", H5T_NATIVE_UINT64, Word(id) * 6, 6, row.data());
  Require(row[0] == Word(id) + 1 && !row[1] && row[3] &&
              row[5] == Checksum(row) &&
              (!expected_bytes || row[3] == expected_bytes) && row[3] <= size,
          name);
  std::string data(row[3], '\0');
  read("Records", H5T_NATIVE_UCHAR, row[2], row[3], data.data());
  Require(H5Fclose(file) >= 0 && Digest(data.data(), data.size()) == row[4],
          name);
  return data;
}
} // namespace lbm3d::case_io
