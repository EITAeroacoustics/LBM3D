#include <ArchiveCollectives.H>
#include <OwnedBoxes.H>
#include "BlockArchive.H"
#include "RecordView.H"
#include <AMReX_BLProfiler.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_PODVector.H>
#include "Hdf5Storage.H"
#include <algorithm>
#include <array>
#include <charconv>
#include <climits>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <sys/resource.h>
#include <variant>
#include <vector>
#include <filesystem>
#include <fstream>
#include <future>
#include <AMReX_Gpu.H>

namespace lbm3d::case_io {
void ValidateDriver(Driver driver) {
  int failed = !archive_io::Probe(driver);
  amrex::ParallelDescriptor::ReduceIntMax(failed);
  if (failed)
    throw std::runtime_error(
        "Invalid driver or cannot configure parallel HDF5 MPIO");
}

namespace {
namespace mpi = amrex::ParallelDescriptor;
using Word = std::uint64_t;
// One entry per owned box. Index rows are in global box order. AA ranges
// are in writer rank order and can be non-contiguous after repartitioning.
using Entry = std::array<Word, 6>;
static_assert(sizeof(Entry) == 48);
constexpr Word batch_bytes = 32 * 1024 * 1024;
constexpr std::size_t batch_boxes = 1024;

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

hid_t Open(std::string const& name, bool write, Driver driver,
           MPI_Comm comm = mpi::Communicator()) {
  // A single-box reader can run before Complete exists, without peers.
  bool const local = comm == MPI_COMM_SELF;
  auto agree = [local](bool ok) {
    int failed = !ok;
    if (!local)
      mpi::ReduceIntMax(failed);
    return !failed;
  };
  if (!write) {
    bool const ready =
        (!local && !mpi::IOProcessor()) || archive_io::Ready(name);
    Require(agree(ready), "expected a single MPIO archive: " + name);
  }
  auto const [file, closed] = archive_io::OpenWith(
      name.c_str(), write ? H5F_ACC_EXCL : H5F_ACC_RDONLY, driver, comm, agree);
  if (!agree(file >= 0 && closed)) {
    // A property close may fail after a successful collective open.
    // Close only when all ranks hold the file. A partial open is fatal.
    if (agree(file >= 0))
      Require(agree(H5Fclose(file) >= 0), name);
    else
      Require(agree(file < 0), name);
    Require(!local, name);
    throw std::runtime_error("Cannot configure or open HDF5 MPIO: " + name);
  }
  if (!agree(archive_io::IdentifyWith(file, write, agree))) {
    // A live identity attribute can cause only its owner to reject H5Fclose
    // while the other ranks block inside the collective file close.
    Require(agree(H5Fget_obj_count(file, H5F_OBJ_ATTR | H5F_OBJ_LOCAL) == 0),
            "HDF5 attribute close failed for " + name);
    Require(agree(H5Fclose(file) >= 0) && !local, name);
    throw std::runtime_error("Invalid HDF5 MPIO identity: " + name);
  }
  return file;
}

using archive_io::Extent;
hid_t Open1D(hid_t file, char const* key, hid_t type, hsize_t length,
             Extent extent, std::string const& name) {
  auto dataset = H5Dopen2(file, key, H5P_DEFAULT);
  Require(dataset >= 0, name);
  archive_io::Space space(H5Dget_space(dataset));
  bool const valid =
      archive_io::Matches(dataset, space, type, length, 1, extent);
  Require(space.Close() && valid, name);
  return dataset;
}

hid_t Dataset(hid_t file, char const* key, hid_t type, hsize_t length,
              bool write, std::string const& name) {
  if (!write)
    return Open1D(file, key, type, length, Extent::Exact, name);
  auto dataset = archive_io::CreateDataset(file, key, type, {&length, 1},
                                           archive_io::Layout::Complete);
  Require(dataset >= 0, name);
  return dataset;
}

// Payload transfers are independent. Empty ranks join metadata and
// close operations but do not issue unmatched payload calls.
struct Transfers {
  hid_t dxpl;
  int failed = 0;
  Word calls = 0;
  Word peak = 0;
  std::string const& name;

  void Move(hid_t dataset, hid_t type, hid_t space, hsize_t count, void* data,
            bool write) {
    if (!count)
      return;
    archive_io::Space memory(archive_io::MemorySpace(count));
    Require(memory >= 0, name);
    archive_io::Selection selection{dataset, type, memory, space, dxpl};
    failed |= !(write ? selection.Write(data) : selection.Read(data));
    ++calls;
    failed |= !memory.Close();
  }

  void Index(hid_t dataset, std::span<Entry> entries, bool write,
             amrex::BoxArray const* boxes = nullptr, hid_t index = -1,
             bool verify_lengths = false) {
    auto rounds = (entries.size() + batch_boxes - 1) / batch_boxes;
    archive_io::Space space(H5Dget_space(dataset));
    Require(space >= 0, name);
    auto expected = HostStorage<Word>();
    auto bounds = HostStorage<std::int64_t>();
    try {
      auto const count = std::min(entries.size(), batch_boxes);
      if (verify_lengths)
        expected.resize(count, amrex::GrowthStrategy::Exact);
      if (boxes)
        bounds.reserve(6 * count, amrex::GrowthStrategy::Exact);
    } catch (...) {
      // Continue to the shared close path, even on an empty peer.
      std::fprintf(stderr, "Archive index buffers: %s\n", name.c_str());
      failed = 1;
    }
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
        bounds.resize((end - first) * 6, amrex::GrowthStrategy::Exact);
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
        for (auto i = first; i < end; ++i)
          expected[i - first] = entries[i][3];
      }
      Move(boxes ? index : dataset, H5T_NATIVE_UINT64, space, (end - first) * 6,
           entries[first].data(), write);
      if (verify_lengths)
        for (auto i = first; i < end; ++i)
          failed |= entries[i][3] != expected[i - first];
    }
    failed |= !space.Close();
  }
};

Word Identity(std::span<Entry const> entries) {
  Word local = 0;
  for (auto const& row : entries)
    local ^= row[5];
  return case_io::GlobalXor(local);
}

Word Checksum(Entry const& row) {
  return Digest(reinterpret_cast<char const*>(row.data()), 5 * sizeof(Word));
}

constexpr std::string_view block_prefix = "LBM3D_HDF5_2 ";

// One canonical line with three unsigned 64-bit words. Bound the read even
// when the archive supplier has written an unterminated or oversized file.
std::string ReadBlockIdentity(std::string const& folder, std::string_view key,
                              std::array<Word, 4>& info) {
  auto const path = folder + "/Identity";
  std::error_code error;
  if (!std::filesystem::is_regular_file(path, error))
    return {};
  std::ifstream file(path, std::ios::binary);
  std::array<char, 128> buffer;
  file.read(buffer.data(), buffer.size());
  std::string_view rest(buffer.data(), file.gcount());
  auto const line = rest;
  if (!file.eof() || file.bad() || !rest.starts_with(block_prefix))
    return {};
  rest.remove_prefix(block_prefix.size());
  if (!rest.starts_with(key))
    return {};
  rest.remove_prefix(key.size());
  for (std::size_t i = 1; i < info.size(); ++i) {
    if (!rest.starts_with(' '))
      return {};
    rest.remove_prefix(1);
    auto const [end, error] =
        std::from_chars(rest.data(), rest.data() + rest.size(), info[i]);
    if (error != std::errc{})
      return {};
    rest.remove_prefix(end - rest.data());
  }
  if (rest != "\n" || !info[1] || !info[2])
    return {};
  return std::string(line);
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

std::string CheckedBlockIdentity(std::string const& directory, bool field) {
  std::array<Word, 4> info{};
  auto identity =
      ReadBlockIdentity(directory, field ? "Values" : "Records", info);
  Require(!identity.empty(), directory + "/Identity");
  auto const path = directory + "/Blocks.h5";
  auto file = Open(path, false, Driver::Mpio, MPI_COMM_SELF);
  Require(H5Fclose(file) >= 0, path);
  return identity;
}

namespace {
using Encode = std::function<std::string(int)>;
enum class Payload { StateFloat, StateDouble, Field, Records };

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

// Exactly one synchronous data source or sink. Borrow the callbacks:
// copying a std::function could allocate before ranks agree on failure.
struct Encoded {
  Encode const& encode;
  std::span<Word const> lengths{};
};
struct Packed {
  StatePacking const& packing;
};
struct Viewed {
  RecordView const& view;
  RecordBatch batch = RecordBatch::Standard;
};
struct FieldValues {
  amrex::MultiFab const& field;
  RecordView const* read = nullptr;
  amrex::MultiFab* fresh_host = nullptr;
};
using Operation = std::variant<Encoded, Packed, Viewed, FieldValues>;
struct ArchiveTransfer {
  Payload kind;
  Operation operation;
  Word identity = 0;
  Driver driver = Driver::Mpio;
};

Word TransferArchive(std::string const& path,
                     amrex::DistributionMapping const& mapping,
                     amrex::Vector<int> const& ids, BlockBytes const& bytes,
                     ArchiveTransfer const& request) {
  BL_PROFILE("LBM.Hdf5Archive");
  auto const& [kind, operation, expected_identity, driver] = request;
  Word identity = expected_identity;
  auto const* encoded = std::get_if<Encoded>(&operation);
  auto const* packed = std::get_if<Packed>(&operation);
  auto const* packing = packed ? &packed->packing : nullptr;
  auto const* viewed = std::get_if<Viewed>(&operation);
  auto const* values = std::get_if<FieldValues>(&operation);
  auto const* field = values ? &values->field : nullptr;
  auto* fresh = values ? values->fresh_host : nullptr;
  auto const* view = values ? values->read : (viewed ? &viewed->view : nullptr);
  bool const write_field = field && !view;
  bool const write = write_field || packing || encoded;
  bool const state =
      kind == Payload::StateFloat || kind == Payload::StateDouble;
  hid_t const type = kind == Payload::Records      ? H5T_NATIVE_UCHAR
                     : kind == Payload::StateFloat ? H5T_NATIVE_FLOAT
                                                   : H5T_NATIVE_DOUBLE;
  auto name = path + (state ? "/State.h5" : "/Blocks.h5");
  char const* key = state                    ? "AA"
                    : kind == Payload::Field ? "Values"
                                             : "Records";
  auto const start_time = mpi::second();
  auto width = H5Tget_size(type);
  Require(width > 0, name);
  Word total = 0;
  if (!state && !write) {
    std::array<Word, 4> info{};
    if (mpi::IOProcessor()) {
      info[0] = !ReadBlockIdentity(path, key, info).empty();
    }
    mpi::Bcast(info.data(), int(info.size()), mpi::IOProcessorNumber());
    total = info[2];
    identity = info[3];
    Require(info[0] && info[1] == mapping.size() && total > 0 &&
                total % width == 0,
            name);
  }

  auto rows = HostStorage<Entry>();
  Word local = 0, offset = 0;
  // The record writer measured lengths in this exact local AMReX order.
  bool const sized_records = encoded != nullptr;
  bool invalid =
      (sized_records && encoded->lengths.size() != ids.size()) ||
      ids.size() > std::numeric_limits<std::ptrdiff_t>::max() / sizeof(Entry);
  if (!invalid) {
    try {
      rows.reserve(ids.size(), amrex::GrowthStrategy::Exact);
      for (int id : ids) {
        auto length = sized_records ? encoded->lengths[rows.size()]
                                    : (bytes ? bytes(id) : width);
        if (!length || length % width ||
            length > std::numeric_limits<Word>::max() - local) {
          invalid = true;
          break;
        }
        rows.push_back({Word(id) + 1, 0, local, length, 0, 0});
        local += length;
      }
    } catch (std::exception const& error) {
      // Do not allocate a diagnostic string before all owners rendezvous.
      std::fprintf(stderr, "Archive index %s: %s\n", name.c_str(),
                   error.what());
      invalid = true;
    } catch (...) {
      std::fprintf(stderr, "Archive index %s: unknown exception\n",
                   name.c_str());
      invalid = true;
    }
  }
  // All ranks, including empty owners, agree before opening any HDF5 object.
  auto const failed_rank = FirstFailure(invalid);
  if (failed_rank != mpi::NProcs())
    throw std::runtime_error(
        "Invalid HDF5 block length or index capacity on rank " +
        std::to_string(failed_rank) + " for " + name);
  if (state || write)
    total = GlobalArchiveBytes(local, name);
  Require(total > 0 && total <= std::numeric_limits<MPI_Offset>::max(), name);
  if (write) {
    offset = RankBase<Word>(local, total);
    Require(offset <= total && local <= total - offset, name);
    for (auto& row : rows)
      row[2] += offset;
  }
  if (write) {
    int overflow = !FitsMpioFile(total, mapping.size(), field != nullptr);
    mpi::ReduceIntMax(overflow);
    if (overflow)
      throw std::runtime_error("HDF5 MPIO file size limit: " + name);
  }
  auto file = Open(name, write, driver);
  auto index = Dataset(file, "Index", H5T_NATIVE_UINT64,
                       Word(mapping.size()) * 6, write, name);
  auto data = Dataset(file, key, type, total / width, write, name);
  archive_io::Properties dxpl(H5Pcreate(H5P_DATASET_XFER));
  Require(dxpl >= 0, name);
  Require(H5Pset_dxpl_mpio(dxpl, H5FD_MPIO_INDEPENDENT) >= 0, name);
  Transfers io{dxpl, 0, 0, 0, name};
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
    bool ordered = true;
    for (int id : ids) {
      auto const& row = rows[pos++];
      if (pos > 1 && row[2] < rows[pos - 2][2])
        ordered = false;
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
    if (!ordered)
      std::sort(rows.begin(), rows.end(),
                [](Entry const& a, Entry const& b) { return a[2] < b[2]; });
  }

  // Bound the staging buffer even when a single FAB exceeds one batch.
  struct Batch {
    std::size_t first;
    Word skip;
  };
  auto batches = HostStorage<Batch>();
  Word const group_limit =
      viewed && viewed->batch == RecordBatch::SurfaceSupport ? 1024 * 1024
                                                             : batch_bytes;
  Word staging_bytes = 0, contiguous = 0, max_block = 0;
  std::string block;
  constexpr auto max_rounds = std::min<std::size_t>(
      INT_MAX, std::numeric_limits<std::ptrdiff_t>::max() / sizeof(Batch));
  // Refuse an unrepresentable run before materializing its first slice.
  // Each local block may require many independent transfers.
  try {
    // Count first. A single large block can span many rounds and most
    // small blocks share a round, so neither estimate is a safe reserve.
    auto plan = [&](bool fill) {
      std::size_t rounds = 0;
      for (std::size_t i = 0; i < rows.size();) {
        auto first = i;
        Word length = 0;
        while (i < rows.size() && i - first < batch_boxes &&
               rows[i][3] <= group_limit - length) {
          max_block = std::max(max_block, rows[i][3]);
          length += rows[i++][3];
        }
        if (i == first) {
          if (1 + (rows[i][3] - 1) / batch_bytes > max_rounds - rounds)
            throw std::length_error("HDF5 archive batch count exceeds limit");
          max_block = std::max(max_block, rows[i][3]);
          if (write_field)
            staging_bytes = batch_bytes;
          else
            contiguous = std::max(contiguous, rows[i][3]);
          auto const chunks = 1 + (rows[i][3] - 1) / batch_bytes;
          if (fill)
            for (Word n = 0; n < chunks; ++n)
              batches[rounds + n] = {i, n * batch_bytes};
          rounds += chunks;
          ++i;
        } else {
          if (rounds == max_rounds)
            throw std::length_error("HDF5 archive batch count exceeds limit");
          if (!write_field && !packing && i - first == 1)
            contiguous = std::max(contiguous, length);
          if (fill)
            batches[rounds] = {first, 0};
          ++rounds;
          if (write_field || i - first > 1)
            staging_bytes = std::max(staging_bytes, length);
        }
      }
      return rounds;
    };
    batches.resize(plan(false), amrex::GrowthStrategy::Exact);
    auto const filled = plan(true);
    AMREX_ALWAYS_ASSERT(filled == batches.size());
    // For contiguous packed writes, share a short tail with its predecessor.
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
  } catch (std::exception const& error) {
    amrex::AllPrint() << error.what() << " for " << name << '\n';
    io.failed = 1;
  }
  if (encoded)
    contiguous =
        max_block; // Variable-length record encoders return a whole block.
  if (fresh)
    contiguous = 0; // The unpublished FAB owns the single-block read buffer.
  // A direct block and a retained caller batch can coexist on the same rank.
  // Account for their payload and table capacities, not allocator overhead.
  Word const staging =
      packing ? std::max<Word>(packing->scratch.capacity(), staging_bytes)
              : staging_bytes;
  Word available = std::numeric_limits<std::ptrdiff_t>::max();
  auto charge = [&](Word count, Word size) {
    if (count > available / size)
      return false;
    available -= count * size;
    return true;
  };
  if (contiguous > block.max_size() ||
      !charge(rows.capacity(), sizeof(Entry)) ||
      !charge(batches.capacity(), sizeof(Batch)) || !charge(staging, 1) ||
      !charge(contiguous, 1))
    io.failed = 1;
  // Round counts differ across ranks. Preserve the common close path.
  mpi::ReduceIntMax(io.failed);
  Word const managed = std::numeric_limits<std::ptrdiff_t>::max() - available;

  int rounds = static_cast<int>(batches.size());
  archive_io::Space space(H5Dget_space(data));
  Require(space >= 0, name);
  // One bounded host allocation. Each byte is supplied by HDF5 or the
  // producer before use. Packed state retains its caller-owned scratch.
  auto temporary = HostStorage<char>();
  std::span<char> buffer;
  try {
    if (!io.failed) {
      if (!packing) {
        temporary.resize(staging_bytes, amrex::GrowthStrategy::Exact);
        buffer = {temporary.data(), temporary.size()};
      } else {
        auto& scratch = packing->scratch;
        if (scratch.size() < staging_bytes) {
          if (scratch.capacity() < staging_bytes)
            scratch = HostStorage<char>();
          scratch.resize(staging_bytes, amrex::GrowthStrategy::Exact);
        }
        buffer = {scratch.data(), scratch.size()};
      }
    }
  } catch (std::exception const& error) {
    amrex::AllPrint() << error.what() << " for " << name << '\n';
    io.failed = 1;
  }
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
                archive_io::Selected(space, length / width),
            name);
    // Record encoders and oversized packed blocks own contiguous block
    // storage. Other packed blocks go directly into the writer's reusable
    // batch.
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
              block = encoded->encode(id);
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
          if (!direct) {
            record = {buffer.data() + cursor, count};
          } else {
            // Index verified each field length and box before any payload I/O.
            char* dst;
            if (fresh) {
              dst = reinterpret_cast<char*>((*fresh)[id].dataPtr());
            } else {
              if (!skip)
                block.resize(row[3]);
              if (block.size() != row[3])
                throw std::runtime_error("Incomplete archive block");
              dst = block.data();
            }
            io.Move(data, type, space, count / width, dst + skip, false);
            if (io.failed)
              break;
            record = {dst, row[3]};
          }
          if (skip + count == row[3]) {
            if (Digest(record.data(), record.size()) != row[4])
              throw std::runtime_error("Invalid archive checksum " + name);
            if (!fresh || !direct)
              (*view)(id, record);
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
  }
  if (write) {
    io.Index(index, rows, true);
    identity = Identity(rows);
  }
  io.failed |= !space.Close();
  io.failed |= !dxpl.Close();
  close_dataset(index, "Index");
  close_dataset(data, key);
  // A V25 MPIO file is written once. Its checked final close follows all
  // child closes. A separate flush would force an extra sync per archive.
  if (write && state)
    io.failed |= H5Fflush(file, H5F_SCOPE_GLOBAL) < 0;
  io.failed |= H5Fclose(file) < 0;
  mpi::ReduceIntMax(io.failed);
  if (io.failed)
    throw std::runtime_error("Parallel HDF5 transfer failed for " + name);
  if (write && state) {
    int const rank = mpi::MyProc();
    if (packing && packing->persistence) {
      // A failed launch must still reach the same statistics and publication
      // votes. An invalid future is a failed local persistence result.
      auto& task = *packing->persistence;
      try {
        if (rank == 0) {
          task = std::async(
              std::launch::async | std::launch::deferred,
              [name, rank] { return archive_io::Persist(name, rank); });
        } else {
          std::promise<bool> done;
          done.set_value(true);
          task = done.get_future();
        }
      } catch (...) {
        task = {};
      }
    } else {
      int failed = 0;
      try {
        failed = !archive_io::Persist(name, rank);
      } catch (...) {
        failed = 1;
      }
      mpi::ReduceIntMax(failed);
      Require(!failed, name);
    }
  }
  if (!state) {
    if (write) {
      int failed = 0;
      if (mpi::IOProcessor()) {
        std::ofstream out(path + "/Identity");
        out << block_prefix << key << " " << mapping.size() << " " << total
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
  Word stats[] = {
      io.peak,
      Word(io.calls),
      Word(rows.size()),
      local,
      max_block,
      Word(packing ? packing->scratch.capacity() : temporary.capacity()),
      managed};
  Word maxima[7] = {};
  auto const gathered = GatherRankValues(stats, 7);
  if (mpi::IOProcessor())
    for (std::size_t i = 0; i < gathered.size(); ++i)
      maxima[i % 7] = std::max(maxima[i % 7], gathered[i]);
  amrex::Print() << "LBM_HDF5 " << (write ? "write" : "read")
                 << " driver=" << DriverName(driver)
                 << " max_batch_bytes=" << maxima[0]
                 << " max_block_bytes=" << maxima[4]
                 << " max_staging_bytes=" << maxima[5]
                 << " max_calls=" << maxima[1]
                 << " max_local_boxes=" << maxima[2]
                 << " max_local_bytes=" << maxima[3] << " bytes=" << total
                 << " max_planned_host_bytes=" << maxima[6]
                 << " seconds=" << mpi::second() - start_time << '\n';
  return identity;
}

void CreateDirectory(std::string const& path) {
  Require(TryCreateArchiveDirectory(path), path);
}

// Empty ranks must also reject invalid values before the I/O rank
// reserves the path. Never remove a directory to recover from rejection.
void CreateStateDirectory(std::string const& path, Driver driver) {
  int const rank = FirstFailure(driver != Driver::Mpio);
  if (rank != mpi::NProcs())
    throw std::runtime_error("invalid archive driver on rank " +
                             std::to_string(rank) + ": " + path);
  CreateDirectory(path);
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
  auto file = Open(name, false, driver);
  auto index =
      Dataset(file, "Index", H5T_NATIVE_UINT64, boxes * 6, false, name);
  Require(H5Dclose(index) >= 0, name);
  // Odd-step off-box links add a variable tail to the valid populations.
  auto type =
      storage == StateStorage::Hdf5Float ? H5T_NATIVE_FLOAT : H5T_NATIVE_DOUBLE;
  auto aa = Open1D(file, "AA", type, minimum_values, Extent::Minimum, name);
  Require(H5Dclose(aa) >= 0 && H5Fclose(file) >= 0, name);
}

namespace {
Word Hdf5Archive(StateStorage storage, Driver driver, std::string const& path,
                 amrex::FabArrayBase const& layout, BlockBytes const& bytes,
                 Operation operation, Word identity = 0) {
  return TransferArchive(
      path, layout.DistributionMap(), layout.IndexArray(), bytes,
      {storage == StateStorage::Hdf5Float ? Payload::StateFloat
                                          : Payload::StateDouble,
       operation, identity, driver});
}
} // namespace

void ReadStateViews(StateStorage storage, Word identity,
                    std::string const& path, amrex::FabArrayBase const& layout,
                    BlockBytes const& bytes, RecordView const& consume,
                    Driver driver) {
  AMREX_ALWAYS_ASSERT(consume);
  Hdf5Archive(storage, driver, path, layout, bytes, Viewed{consume}, identity);
}

Word WritePackedState(StateStorage storage, std::string const& path,
                      amrex::FabArrayBase const& layout,
                      BlockBytes const& bytes, StatePacking const& packing,
                      Driver driver) {
  AMREX_ALWAYS_ASSERT(packing.fill);
  CreateStateDirectory(path, driver);
  return Hdf5Archive(storage, driver, path, layout, bytes, Packed{packing});
}

void WriteField(std::string const& path, amrex::MultiFab const& field) {
  CreateDirectory(path);
  AMREX_ALWAYS_ASSERT(field.arena()->isHostAccessible());
  TransferArchive(path, field.DistributionMap(), field.IndexArray(),
                  FieldBytes(field), {Payload::Field, FieldValues{field}});
}

void ReadField(std::string const& path, amrex::MultiFab& field,
               bool fresh_host) {
  AMREX_ALWAYS_ASSERT(!fresh_host || field.arena()->isHostAccessible());
  // Both copies finish while the verified batch is still borrowed.
  RecordView const copy = [&](int id, std::string_view data) {
    auto* dst = field[id].dataPtr();
    if (field.arena()->isHostAccessible())
      std::memcpy(dst, data.data(), data.size());
    else
      amrex::Gpu::htod_memcpy(dst, data.data(), data.size());
  };
  TransferArchive(path, field.DistributionMap(), field.IndexArray(),
                  FieldBytes(field),
                  {Payload::Field,
                   FieldValues{field, &copy, fresh_host ? &field : nullptr}});
}

void WriteArchive(std::string const& path, RecordLayout const& layout,
                  Encode const& encode, unsigned threads) {
  CreateDirectory(path);
  auto const& ids = layout.Ids();
  // Only retain lengths between sizing and packing. Worker threads never call
  // MPI.
  auto lengths = HostStorage<Word>();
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
    std::fprintf(stderr, "Archive record %s: %s\n", path.c_str(), error.what());
    failed = 1;
  } catch (...) {
    std::fprintf(stderr, "Archive record %s: unknown exception\n",
                 path.c_str());
    failed = 1;
  }
  auto const owner = FirstFailure(failed);
  if (owner != mpi::NProcs())
    throw std::runtime_error("Cannot encode " + path + " on rank " +
                             std::to_string(owner));
  TransferArchive(
      path, layout.mapping, ids, {},
      {Payload::Records, Encoded{encode, {lengths.data(), lengths.size()}}});
}

void WritePackedRecords(std::string const& path, RecordLayout const& layout,
                        BlockBytes const& bytes, StatePacking const& packing) {
  int const rank = FirstFailure(!bytes || !packing.fill || packing.persistence);
  if (rank != mpi::NProcs())
    throw std::runtime_error("Invalid record packing on rank " +
                             std::to_string(rank) + " for " + path);
  CreateDirectory(path);
  TransferArchive(path, layout.mapping, layout.Ids(), bytes,
                  {Payload::Records, Packed{packing}});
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
  TransferArchive(path, layout.mapping, layout.Ids(), {},
                  {Payload::Records, Viewed{consume, batch}});
}

// A surface or slice may request just one local box, with no matching call on
// other ranks. An independent handle cannot join world collectives.
std::string ReadBlock(std::string const& path, int id, Word expected_bytes) {
  auto name = path + "/Blocks.h5";
  auto file = Open(name, false, Driver::Mpio, MPI_COMM_SELF);
  hsize_t size = 0;
  Require(id >= 0 && H5Fget_filesize(file, &size) >= 0, name);
  auto read = [&](char const* key, hid_t type, hsize_t start, hsize_t count,
                  void* output) {
    Require(start <= std::numeric_limits<hsize_t>::max() - count, name);
    auto dataset =
        Open1D(file, key, type, start + count, Extent::Minimum, name);
    archive_io::Space space(H5Dget_space(dataset));
    archive_io::Space memory(archive_io::MemorySpace(count));
    archive_io::Selection selection{dataset, type, memory, space, H5P_DEFAULT};
    bool ok = space >= 0 && memory >= 0 &&
              archive_io::SelectRows(space, start, count, 1) &&
              selection.Read(output);
    ok &= memory.Close();
    ok &= space.Close();
    ok &= H5Dclose(dataset) >= 0;
    Require(ok, name);
  };
  Entry row{};
  read("Index", H5T_NATIVE_UINT64, Word(id) * 6, 6, row.data());
  Require(row[0] == Word(id) + 1 && !row[1] && row[3] &&
              row[5] == Checksum(row) &&
              (!expected_bytes || row[3] == expected_bytes) && row[2] <= size &&
              row[3] <= size - row[2],
          name);
  std::string data;
  try {
    data.resize(row[3]);
  } catch (...) {
    // SELF only. There is no matching world operation for this box.
    Require(H5Fclose(file) >= 0, name);
    throw;
  }
  read("Records", H5T_NATIVE_UCHAR, row[2], row[3], data.data());
  Require(H5Fclose(file) >= 0 && Digest(data.data(), data.size()) == row[4],
          name);
  return data;
}
} // namespace lbm3d::case_io
