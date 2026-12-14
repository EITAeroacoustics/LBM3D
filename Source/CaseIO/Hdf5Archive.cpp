#include "StateFile.H"
#include <AMReX_BLProfiler.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <hdf5.h>
#include <algorithm>
#include <array>
#include <climits>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>
#include <filesystem>
#include <fstream>
#include <future>
#include <AMReX_VisMF.H>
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

void Require(bool ok, std::string const& name) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      ok, "Invalid or unavailable parallel HDF5 checkpoint or package " + name);
}

hid_t Open(std::string const& name, bool write, StateDriver driver) {
  auto access = H5Pcreate(H5P_FILE_ACCESS);
  Require(access >= 0, name);
  if (driver == StateDriver::Mpio) {
    Require(H5Pset_fapl_mpio(access, mpi::Communicator(), MPI_INFO_NULL) >= 0,
            name);
  } else {
#ifdef H5_HAVE_SUBFILING_VFD
    Require(H5Pset_mpi_params(access, mpi::Communicator(), MPI_INFO_NULL) >=
                    0 &&
                H5Pset_fapl_subfiling(access, nullptr) >= 0,
            name);
#else
    Require(false, name);
#endif
  }
  auto file = write ? H5Fcreate(name.c_str(), H5F_ACC_EXCL, H5P_DEFAULT, access)
                    : H5Fopen(name.c_str(), H5F_ACC_RDONLY, access);
  Require(file >= 0 && H5Pclose(access) >= 0, name);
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

// Every MPIO rank enters each round, even if it has no more selections.
// Subfiling in HDF5 1.14.6 only supports independent raw transfers.
struct Transfers {
  hid_t dxpl;
  bool collective;
  int failed = 0;
  int actual = 0;
  int calls = 0;
  Word peak = 0;
  std::string name;

  void Move(hid_t dataset, hid_t type, hid_t space, hsize_t count, void* data,
            bool write) {
    if (!count && !collective)
      return;
    hsize_t length = std::max<hsize_t>(1, count);
    hid_t memory = H5Screate_simple(1, &length, nullptr);
    Require(memory >= 0 && (count || H5Sselect_none(memory) >= 0), name);
    Word dummy = 0;
    void* buffer = count ? data : &dummy;
    auto status = write ? H5Dwrite(dataset, type, memory, space, dxpl, buffer)
                        : H5Dread(dataset, type, memory, space, dxpl, buffer);
    H5D_mpio_actual_io_mode_t mode = H5D_MPIO_NO_COLLECTIVE;
    if (status < 0 || H5Pget_mpio_actual_io_mode(dxpl, &mode) < 0)
      failed = 1;
    actual |= 1 << static_cast<int>(mode);
    ++calls;
    failed |= H5Sclose(memory) < 0;
  }

  int Rounds(int local) const {
    if (collective)
      mpi::ReduceIntMax(local);
    return local;
  }

  void Index(hid_t dataset, std::vector<Entry>& entries, bool write,
             amrex::BoxArray const* boxes = nullptr) {
    int rounds = Rounds(
        static_cast<int>((entries.size() + batch_boxes - 1) / batch_boxes));
    auto space = H5Dget_space(dataset);
    Require(space >= 0, name);
    for (int round = 0; round < rounds; ++round) {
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
      if (!boxes) {
        Move(dataset, H5T_NATIVE_UINT64, space, (end - first) * 6,
             first < end ? entries[first].data() : nullptr, write);
        continue;
      }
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
      if (!write)
        check(false);
    }
    failed |= H5Sclose(space) < 0;
  }
};

Word Identity(std::vector<Entry> const& entries) {
  Word local = 0, global = 0;
  for (auto const& row : entries)
    local ^= row[5];
  BL_MPI_REQUIRE(MPI_Allreduce(&local, &global, 1, MPI_UINT64_T, MPI_BXOR,
                               mpi::Communicator()));
  return global;
}

Word Checksum(Entry const& row) {
  return Digest(reinterpret_cast<char const*>(row.data()), 5 * sizeof(Word));
}
} // namespace

StateDriver AutoCheckpointDriver() {
#ifdef H5_HAVE_SUBFILING_VFD
  int provided = 0;
  BL_MPI_REQUIRE(MPI_Query_thread(&provided));
  int unavailable = provided != MPI_THREAD_MULTIPLE;
  // All ranks must enter communicator setup together. Probe before creating
  // any checkpoint files, never retry a partially written file with MPIO.
  mpi::ReduceIntMax(unavailable);
  if (!unavailable) {
    auto access = H5Pcreate(H5P_FILE_ACCESS);
    Require(access >= 0, "checkpoint driver probe");
    Require(H5Pset_mpi_params(access, mpi::Communicator(), MPI_INFO_NULL) >= 0,
            "checkpoint communicator");
    H5E_BEGIN_TRY { unavailable = H5Pset_fapl_subfiling(access, nullptr) < 0; }
    H5E_END_TRY;
    Require(H5Pclose(access) >= 0, "checkpoint driver probe");
    mpi::ReduceIntMax(unavailable);
    if (!unavailable)
      return StateDriver::Subfiling;
    amrex::Print()
        << "LBM_CHECKPOINT_AUTO fallback=mpio reason=subfiling_setup_failed\n";
  } else {
    amrex::Print()
        << "LBM_CHECKPOINT_AUTO fallback=mpio reason=mpi_thread_level\n";
  }
#else
  amrex::Print()
      << "LBM_CHECKPOINT_AUTO fallback=mpio reason=no_subfiling_vfd\n";
#endif
  return StateDriver::Mpio;
}

void ValidateDriver(StateDriver driver) {
  if (driver == StateDriver::Mpio)
    return;
  if (driver != StateDriver::Subfiling)
    throw std::invalid_argument("HDF5 V1 checkpoints are read-only");
#ifdef H5_HAVE_SUBFILING_VFD
  int provided = 0;
  BL_MPI_REQUIRE(MPI_Query_thread(&provided));
  if (provided != MPI_THREAD_MULTIPLE)
    throw std::runtime_error("Subfiling requires MPI_THREAD_MULTIPLE. Build "
                             "AMReX with AMReX_MPI_THREAD_MULTIPLE=ON.");
#else
  throw std::runtime_error("Subfiling requires HDF5_ENABLE_SUBFILING_VFD=ON");
#endif
}

namespace {
using Encode = std::function<std::string(int)>;
using Decode = std::function<void(int, std::string const&)>;
enum class Payload { State, Field, Records };

Word TransferArchive(std::string const& path, Payload kind, hid_t type,
                     StateDriver driver,
                     amrex::DistributionMapping const& mapping,
                     amrex::Vector<int> const& ids, BlockBytes const& bytes,
                     Encode const& encode, Decode const& decode, Word identity,
                     amrex::BoxArray const* boxes = nullptr) {
  BL_PROFILE("LBM.Hdf5Archive");
  bool write = static_cast<bool>(encode);
  bool state = kind == Payload::State;
  auto name = path + (state ? "/State.h5" : "/Blocks.h5");
  char const* key = state                    ? "AA"
                    : kind == Payload::Field ? "Values"
                                             : "Records";
  auto const start_time = MPI_Wtime();
  auto width = H5Tget_size(type);
  Require(width > 0, name);
  Word total = 0;
  if (!state && !write) {
    std::ifstream header(path + "/Identity");
    std::string version, stored_key;
    Word count = 0;
    header >> version >> stored_key >> count >> total >> identity;
    Require(header && version == "LBM3D_HDF5_1" && stored_key == key &&
                count == mapping.size() && total > 0 && total % width == 0,
            name);
  }

  std::vector<Entry> rows;
  rows.reserve(ids.size());
  Word local = 0, offset = 0;
  for (int id : ids) {
    auto length = bytes ? bytes(id) : width;
    Require(length > 0 && length % width == 0 &&
                length <= std::numeric_limits<Word>::max() - local,
            name);
    rows.push_back({Word(id) + 1, 0, local, length, 0, 0});
    local += length;
  }
  if (state || write)
    BL_MPI_REQUIRE(MPI_Allreduce(&local, &total, 1, MPI_UINT64_T, MPI_SUM,
                                 mpi::Communicator()));
  Require(total > 0 && total <= std::numeric_limits<MPI_Offset>::max(), name);
  if (write) {
    BL_MPI_REQUIRE(MPI_Exscan(&local, &offset, 1, MPI_UINT64_T, MPI_SUM,
                              mpi::Communicator()));
    if (mpi::MyProc() == 0)
      offset = 0;
    Require(offset <= total && local <= total - offset, name);
    for (auto& row : rows)
      row[2] += offset;
  }
  auto file = Open(name, write, driver);
  auto index = Dataset(file, "Index", H5T_NATIVE_UINT64,
                       Word(mapping.size()) * 6, write, name);
  auto data = Dataset(file, key, type, total / width, write, name);
  bool collective = driver == StateDriver::Mpio;
  auto dxpl = H5Pcreate(H5P_DATASET_XFER);
  Require(dxpl >= 0 &&
              H5Pset_dxpl_mpio(dxpl, collective ? H5FD_MPIO_COLLECTIVE
                                                : H5FD_MPIO_INDEPENDENT) >= 0,
          name);
  Transfers io{dxpl, collective, 0, 0, 0, 0, name};
  if (boxes) {
    auto bounds = Dataset(file, "Boxes", H5T_NATIVE_INT64,
                          Word(mapping.size()) * 6, write, name);
    io.Index(bounds, rows, write, boxes);
    io.failed |= H5Dclose(bounds) < 0;
  }
  if (!write) {
    io.Index(index, rows, false);
    std::size_t pos = 0;
    for (int id : ids) {
      auto const& row = rows[pos++];
      if (row[0] != Word(id) + 1 || row[1] != 0 || row[2] % width ||
          row[2] > total || !row[3] || row[3] % width ||
          (bytes && row[3] != bytes(id)) || row[3] > total - row[2] ||
          row[5] != Checksum(row))
        io.failed = 1;
    }
    local = 0;
    for (auto const& row : rows) {
      if (row[3] > total - local)
        io.failed = 1;
      else
        local += row[3];
    }
    Word sum = 0;
    BL_MPI_REQUIRE(MPI_Allreduce(&local, &sum, 1, MPI_UINT64_T, MPI_SUM,
                                 mpi::Communicator()));
    io.failed |= sum != total;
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
  for (std::size_t i = 0; i < rows.size();) {
    auto first = i;
    Word length = 0;
    while (i < rows.size() && i - first < batch_boxes &&
           rows[i][3] <= batch_bytes - length)
      length += rows[i++][3];
    if (i == first) {
      for (Word begin = 0; begin < rows[i][3]; begin += batch_bytes)
        batches.emplace_back(i, begin);
      ++i;
    } else
      batches.emplace_back(first, 0);
  }
  Require(batches.size() <= INT_MAX, name);
  int rounds = io.Rounds(static_cast<int>(batches.size()));
  auto space = H5Dget_space(data);
  Require(space >= 0, name);
  std::vector<char> buffer;
  buffer.reserve(std::min(local, batch_bytes));
  std::string block;
  for (int round = 0; round < rounds; ++round) {
    Require(H5Sselect_none(space) >= 0, name);
    if (round >= batches.size()) {
      io.Move(data, type, space, 0, nullptr, write);
      continue;
    }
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
    buffer.resize(length);
    io.peak = std::max(io.peak, length);
    if (!write)
      io.Move(data, type, space, length / width, buffer.data(), false);
    Word cursor = 0;
    try {
      for (auto i = first; i < end; ++i) {
        auto& row = rows[i];
        int id = static_cast<int>(row[0] - 1);
        auto count = std::min(batch_bytes, row[3] - skip);
        if (write) {
          if (!skip) {
            block = encode(id);
            if (block.size() != row[3])
              throw std::runtime_error("archive block size changed");
            row[4] = Digest(block.data(), block.size());
            row[5] = Checksum(row);
          }
          if (block.size() != row[3])
            throw std::runtime_error("Incomplete archive block");
          std::memcpy(buffer.data() + cursor, block.data() + skip, count);
        } else {
          if (!skip)
            block.resize(row[3]);
          std::memcpy(block.data() + skip, buffer.data() + cursor, count);
          if (skip + count == row[3]) {
            if (Digest(block.data(), block.size()) != row[4])
              throw std::runtime_error("Invalid archive checksum " + name);
            decode(id, block);
          }
        }
        cursor += count;
      }
    } catch (std::exception const& error) {
      amrex::AllPrint() << error.what() << '\n';
      io.failed = 1;
    }
    if (write)
      io.Move(data, type, space, length / width, buffer.data(), true);
  }
  if (write) {
    io.Index(index, rows, true);
    identity = Identity(rows);
  }
  io.failed |= H5Sclose(space) < 0;
  io.failed |= H5Pclose(dxpl) < 0;
  io.failed |= H5Dclose(index) < 0;
  io.failed |= H5Dclose(data) < 0;
  if (write)
    io.failed |= H5Fflush(file, H5F_SCOPE_GLOBAL) < 0;
  io.failed |= H5Fclose(file) < 0;
  mpi::ReduceIntMax(io.failed);
  if (io.failed)
    throw std::runtime_error("Parallel HDF5 transfer failed for " + name);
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
  int modes = 0;
  BL_MPI_REQUIRE(MPI_Allreduce(&io.actual, &modes, 1, MPI_INT, MPI_BOR,
                               mpi::Communicator()));
  // A single packed FAB may span multiple transfer batches. Report its
  // separate payload bound without introducing an additional reduction.
  Word max_block = 0;
  for (auto const& row : rows)
    max_block = std::max(max_block, row[3]);
  Word stats[] = {io.peak, Word(io.calls), Word(rows.size()), local, max_block};
  Word maxima[5] = {};
  BL_MPI_REQUIRE(MPI_Reduce(stats, maxima, 5, MPI_UINT64_T, MPI_MAX,
                            mpi::IOProcessorNumber(), mpi::Communicator()));
  amrex::Print() << "LBM_HDF5 " << (write ? "write" : "read")
                 << " driver=" << (collective ? "mpio" : "subfiling")
                 << " actual_mode_mask=" << modes
                 << " max_batch_bytes=" << maxima[0]
                 << " max_block_bytes=" << maxima[4]
                 << " max_calls=" << maxima[1]
                 << " max_local_boxes=" << maxima[2]
                 << " max_local_bytes=" << maxima[3] << " bytes=" << total
                 << " seconds=" << MPI_Wtime() - start_time << '\n';
  return identity;
}

void CreateDirectory(std::string const& path) {
  int failed = 0;
  if (mpi::IOProcessor()) {
    std::error_code ec;
    failed = !std::filesystem::create_directory(path, ec);
  }
  mpi::ReduceIntMax(failed);
  Require(!failed, path);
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

void CheckStateArchive(StateStorage storage, StateDriver driver,
                       std::string const& path, Word boxes,
                       Word minimum_values) {
  auto const name = path + "/State.h5";
  // Only the I/O rank stats the stub. Open through the reader's actual
  // driver on every rank so Subfiling can resolve its configuration/shards.
  int available = 0;
  if (mpi::IOProcessor()) {
    std::error_code error;
    available = std::filesystem::is_regular_file(name, error) &&
                std::filesystem::file_size(name, error) > 0 && !error;
  }
  mpi::Bcast(&available, 1, mpi::IOProcessorNumber());
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(available,
                                   "Missing or empty HDF5 checkpoint " + name);
  bool const external = driver == StateDriver::Hdf5V1;
  auto file = Open(name, false, external ? StateDriver::Mpio : driver);
  if (!external) {
    auto index =
        Dataset(file, "Index", H5T_NATIVE_UINT64, boxes * 6, false, name);
    Require(H5Dclose(index) >= 0, name);
  }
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

Word WriteStateArchive(StateStorage storage, StateDriver driver,
                       std::string const& path,
                       amrex::FabArrayBase const& layout,
                       BlockBytes const& bytes, Encode const& encode) {
  AMREX_ALWAYS_ASSERT(driver != StateDriver::Hdf5V1 && encode);
  CreateDirectory(path);
  return Hdf5Archive(storage, driver, path, layout, bytes, encode, {}, 0);
}

Word Hdf5Archive(StateStorage storage, StateDriver driver,
                 std::string const& path, amrex::FabArrayBase const& layout,
                 BlockBytes const& bytes, Encode const& encode,
                 Decode const& decode, Word identity) {
  return TransferArchive(path, Payload::State,
                         storage == StateStorage::Hdf5Float ? H5T_NATIVE_FLOAT
                                                            : H5T_NATIVE_DOUBLE,
                         driver, layout.DistributionMap(), layout.IndexArray(),
                         bytes, encode, decode, identity);
}

void WriteField(std::string const& path, amrex::MultiFab const& field) {
  CreateDirectory(path);
  auto bytes = FieldBytes(field);
  TransferArchive(
      path, Payload::Field, H5T_NATIVE_DOUBLE, StateDriver::Mpio,
      field.DistributionMap(), field.IndexArray(), bytes,
      [&](int id) {
        AMREX_ALWAYS_ASSERT(field.arena()->isHostAccessible());
        auto data = field[id].dataPtr();
        return std::string(reinterpret_cast<char const*>(data), bytes(id));
      },
      {}, 0, &field.boxArray());
}

void ReadField(std::string const& path, amrex::MultiFab& field) {
  if (!std::filesystem::exists(path) && std::filesystem::exists(path + "_H")) {
    amrex::VisMF::Read(field, path);
    return;
  }
  TransferArchive(
      path, Payload::Field, H5T_NATIVE_DOUBLE, StateDriver::Mpio,
      field.DistributionMap(), field.IndexArray(), FieldBytes(field), {},
      [&](int id, std::string const& data) {
        if (field.arena()->isHostAccessible())
          std::memcpy(field[id].dataPtr(), data.data(), data.size());
        else
          amrex::Gpu::htod_memcpy(field[id].dataPtr(), data.data(),
                                  data.size());
      },
      0, &field.boxArray());
}

void WriteArchive(std::string const& path,
                  amrex::DistributionMapping const& mapping,
                  Encode const& encode, unsigned threads) {
  CreateDirectory(path);
  auto ids = Owned(mapping);
  // Only retain lengths between sizing and packing. Worker threads never call
  // MPI.
  std::vector<Word> lengths;
  lengths.reserve(ids.size());
  int failed = 0;
  try {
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
  TransferArchive(
      path, Payload::Records, H5T_NATIVE_UCHAR, StateDriver::Mpio, mapping, ids,
      [&](int id) {
        return lengths.at(std::lower_bound(ids.begin(), ids.end(), id) -
                          ids.begin());
      },
      encode, {}, 0);
}

void ReadArchive(std::string const& path,
                 amrex::DistributionMapping const& mapping,
                 Decode const& decode) {
  auto ids = Owned(mapping);
  if (std::filesystem::exists(path + "/Index") &&
      !std::filesystem::exists(path + "/Identity")) {
    int failed = 0;
    try {
      for (int id : ids)
        decode(id, ReadLegacyBlock(path, id, 0));
    } catch (std::exception const& error) {
      amrex::AllPrint() << error.what() << '\n';
      failed = 1;
    }
    mpi::ReduceIntMax(failed);
    if (failed)
      throw std::runtime_error("Failed to read legacy records " + path);
    return;
  }
  TransferArchive(path, Payload::Records, H5T_NATIVE_UCHAR, StateDriver::Mpio,
                  mapping, ids, {}, {}, decode, 0);
}

// A surface or slice may request just one local box, with no matching call on
// other ranks. Use a read-only serial handle for that immutable archive.
std::string ReadBlock(std::string const& path, int id, Word expected_bytes) {
  if (std::filesystem::exists(path + "/Index") &&
      !std::filesystem::exists(path + "/Identity"))
    return ReadLegacyBlock(path, id, expected_bytes);
  auto name = path + "/Blocks.h5";
  auto file = H5Fopen(name.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  Require(file >= 0 && id >= 0, name);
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
              (!expected_bytes || row[3] == expected_bytes) &&
              row[3] <= std::filesystem::file_size(name),
          name);
  std::string data(row[3], '\0');
  read("Records", H5T_NATIVE_UCHAR, row[2], row[3], data.data());
  Require(H5Fclose(file) >= 0 && Digest(data.data(), data.size()) == row[4],
          name);
  return data;
}
} // namespace lbm3d::case_io
