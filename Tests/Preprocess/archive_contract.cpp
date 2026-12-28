// Linux CPU contract. Run with three ranks in a fresh temporary directory.
#include "TestCheck.H"
#include <ArchiveCollectives.H>
#include <BlockArchive.H>

#include <AMReX.H>
#include <AMReX_MultiFab.H>
#include <algorithm>
#include <AMReX_ParallelDescriptor.H>

#include <hdf5.h>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <future>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
namespace pd = amrex::ParallelDescriptor;
namespace io = lbm3d::case_io;
namespace fs = std::filesystem;

// Inject one local HDF5 error on a rank that owns no records.
enum class Fault { None, Access, UserBlock, CloseAccess, MarkerSpace };
thread_local Fault fault = Fault::None;
thread_local bool leave_attribute_open = false;
thread_local bool leave_dataset_open = false;
thread_local bool injected = false;
thread_local hid_t access_to_fail = -1;
} // namespace

extern "C" herr_t __real_H5Aclose(hid_t);
extern "C" herr_t __wrap_H5Aclose(hid_t attr) {
  return leave_attribute_open ? -1 : __real_H5Aclose(attr);
}

extern "C" herr_t __real_H5Dclose(hid_t);
extern "C" herr_t __wrap_H5Dclose(hid_t dataset) {
  // Deliberately retain a live object on the empty rank. Returning an error
  // after a successful close would not exercise this failure mode.
  if (leave_dataset_open)
    return -1;
  return __real_H5Dclose(dataset);
}

extern "C" herr_t __real_H5Pset_userblock(hid_t, hsize_t);
extern "C" herr_t __wrap_H5Pset_userblock(hid_t props, hsize_t size) {
  if (fault == Fault::UserBlock) {
    injected = true;
    return -1;
  }
  return __real_H5Pset_userblock(props, size);
}

extern "C" hid_t __real_H5Screate(H5S_class_t);
extern "C" hid_t __wrap_H5Screate(H5S_class_t type) {
  if (fault == Fault::MarkerSpace && type == H5S_SCALAR) {
    injected = true;
    return -1;
  }
  return __real_H5Screate(type);
}

extern "C" herr_t __real_H5Pclose(hid_t);
extern "C" herr_t __wrap_H5Pclose(hid_t props) {
  auto const status = __real_H5Pclose(props);
  if (props >= 0 && props == access_to_fail && status >= 0) {
    access_to_fail = -1;
    injected = true;
    return -1;
  }
  return status;
}

extern "C" herr_t __real_H5Pset_fapl_mpio(hid_t, MPI_Comm, MPI_Info);
extern "C" herr_t __wrap_H5Pset_fapl_mpio(hid_t access, MPI_Comm comm,
                                          MPI_Info info) {
  // The real setup can duplicate a communicator. All ranks must enter.
  auto const status = __real_H5Pset_fapl_mpio(access, comm, info);
  if (fault == Fault::CloseAccess && status >= 0)
    access_to_fail = access;
  if (fault == Fault::Access && status >= 0) {
    injected = true;
    return -1;
  }
  return status;
}

namespace {
template <class Operation>
void ExpectRejection(std::string_view reason, Operation run) {
  try {
    run();
  } catch (std::runtime_error const& e) {
    LBM_TEST_CHECK(std::string_view(e.what()).find(reason) !=
                   std::string_view::npos);
    return;
  }
  LBM_TEST_CHECK(false);
}

template <class Operation> void RejectOnAllRanks(Fault mode, Operation run) {
  fault = pd::MyProc() == 1 ? mode : Fault::None;
  injected = false;
  ExpectRejection("MPIO", run);
  fault = Fault::None;
  LBM_TEST_CHECK(injected == (pd::MyProc() == 1));
}

std::string Record(int id) {
  return std::string(id + 1, '\0') + std::to_string(id);
}

void CheckStateDriver(bool packed) {
  // Only the empty rank supplies a retired or unknown driver.
  amrex::BoxArray boxes(amrex::Box(amrex::IntVect(0), amrex::IntVect(1)));
  amrex::DistributionMapping owners(amrex::Vector<int>{0});
  amrex::MultiFab field(boxes, owners, 1, 0);
  std::string const path = packed ? "packed" : "encoded";
  bool touched = false;
  auto write = [&](io::Driver driver) {
    constexpr auto storage = io::StateStorage::Hdf5Float;
    auto bytes = [&](int) {
      touched = true;
      return sizeof(float);
    };
    if (packed) {
      auto scratch = io::HostStorage<char>();
      io::StatePacking packing{scratch, [&](int, std::span<char> data) {
                                 touched = true;
                                 std::fill(data.begin(), data.end(), 0);
                               }};
      io::WritePackedState(storage, path, field, bytes, packing, driver);
    } else {
      io::WriteStateArchive(
          storage, path, field, bytes,
          [&](int) {
            touched = true;
            return std::string(sizeof(float), 0);
          },
          driver);
    }
  };
  auto reject = [&](int value) {
    touched = false;
    ExpectRejection("invalid archive driver on rank 1", [&] {
      write(pd::MyProc() == 1 ? static_cast<io::Driver>(value)
                              : io::Driver::Mpio);
    });
    LBM_TEST_CHECK(!touched);
  };
  for (int value : {1, 99}) {
    reject(value);
    LBM_TEST_CHECK(!std::filesystem::exists(path));
    pd::Barrier();
  }
  write(io::Driver::Mpio);
  auto const archive = path + "/State.h5";
  auto const size = std::filesystem::file_size(archive);
  reject(1);
  LBM_TEST_CHECK(size > 0 && std::filesystem::file_size(archive) == size);
  io::CheckStateArchive(io::StateStorage::Hdf5Float, path, 1, 1,
                        io::Driver::Mpio);
}

// A size callback runs only on the owner. Empty ranks must reject the
// same error before opening the file, even for a non-standard exception.
void CheckSizeFailure(io::RecordLayout const& layout) {
  amrex::BoxArray boxes(amrex::Box(amrex::IntVect(0), amrex::IntVect(1)));
  amrex::DistributionMapping owners(amrex::Vector<int>{1});
  amrex::MultiFab field(boxes, owners, 1, 0);
  auto scratch = io::HostStorage<char>();
  ExpectRejection("index capacity on rank 1", [&] {
    io::WritePackedState(
        io::StateStorage::Hdf5Float, "bad-size", field,
        [](int) -> std::uint64_t { throw Fault::Access; },
        {scratch,
         [](int, std::span<char>) { amrex::Abort("unexpected fill"); }},
        io::Driver::Mpio);
  });
  LBM_TEST_CHECK(!fs::exists("bad-size/State.h5"));

  // On rank two, record 2 is encoded by the second worker in a batch.
  ExpectRejection("bad-record on rank 2", [&] {
    io::WriteArchive(
        "bad-record", layout,
        [](int id) {
          if (id == 2)
            throw Fault::Access;
          return Record(id);
        },
        2);
  });
  LBM_TEST_CHECK(!fs::exists("bad-record/Blocks.h5"));
}

void CheckPackedRecords(io::RecordLayout const& layout) {
  auto scratch = io::HostStorage<char>();
  auto fixed = [](int) { return 1; };
  auto fill = [](int id, std::span<char> data) {
    std::fill(data.begin(), data.end(), static_cast<char>('a' + id));
  };
  std::future<bool> task;
  ExpectRejection("Invalid record packing on rank 1", [&] {
    io::WritePackedRecords(
        "packed-task", layout, fixed,
        {scratch, fill, pd::MyProc() == 1 ? &task : nullptr});
  });
  LBM_TEST_CHECK(!fs::exists("packed-task"));
  ExpectRejection("index capacity on rank 2", [&] {
    io::WritePackedRecords("packed-zero", layout,
                           [](int id) { return id == 2 ? 0 : 1; },
                           {scratch, fill});
  });
  LBM_TEST_CHECK(!fs::exists("packed-zero/Blocks.h5"));
  ExpectRejection("Parallel HDF5 transfer failed", [&] {
    io::WritePackedRecords("packed-fail", layout, fixed,
                           {scratch, [](int id, std::span<char> data) {
                              if (id == 0)
                                throw Fault::Access;
                              data.front() = 'x';
                            }});
  });
  LBM_TEST_CHECK(!fs::exists("packed-fail/Identity"));

  // A multi-slice record between two short records is filled only once.
  constexpr std::size_t window = 32u << 20;
  auto length = [](int id) {
    return id == 2 ? window + 13 : std::size_t(id + 1);
  };
  std::size_t sizes = 0, fills = 0, reads = 0;
  io::WritePackedRecords("packed-rows", layout,
                         [&](int id) {
                           ++sizes;
                           return length(id);
                         },
                         {scratch, [&](int id, std::span<char> data) {
                            ++fills;
                            LBM_TEST_CHECK(data.size() == length(id));
                            fill(id, data);
                          }});
  auto const& ids = layout.Ids();
  LBM_TEST_CHECK(sizes == ids.size() && fills == ids.size());
  LBM_TEST_CHECK(scratch.size() <= window);
  io::ReadRecordViews(
      "packed-rows", layout,
      [&](int id, std::string_view data) {
        LBM_TEST_CHECK(reads < ids.size() && id == ids[reads]);
        ++reads;
        LBM_TEST_CHECK(data.size() == length(id));
        LBM_TEST_CHECK(std::all_of(data.begin(), data.end(),
                                   [id](char c) { return c == 'a' + id; }));
      },
      io::RecordBatch::Standard);
  LBM_TEST_CHECK(reads == ids.size());
}

void Verify(bool close_failure, bool marker_failure) {
  LBM_TEST_CHECK(pd::NProcs() == 3);
  int const rank = pd::MyProc();
  // A retired or unknown numeric driver on just one rank must fail everywhere.
  for (int value : {1, 99}) {
    auto invalid = static_cast<io::Driver>(value);
    LBM_TEST_CHECK(std::string_view(io::DriverName(invalid)) != "mpio");
    ExpectRejection("MPIO", [&] {
      io::ValidateDriver(rank == 1 ? invalid : io::Driver::Mpio);
    });
  }
  io::ValidateDriver(io::Driver::Mpio);
  for (int bit = 0; bit < 64; ++bit) {
    auto const mask = std::uint64_t{1} << bit;
    // One copy of the bit and two copies of every complementary bit.
    auto const value = rank == bit % 3 ? mask : ~mask;
    LBM_TEST_CHECK(io::GlobalXor(value) == mask);
  }

  // Rank one has no rows to write but must veto the collective open.
  amrex::DistributionMapping const owners(amrex::Vector<int>{2, 0, 2, 0, 2, 0});
  io::RecordLayout const layout(owners);
  if (close_failure || marker_failure) {
    leave_dataset_open = close_failure && rank == 1;
    leave_attribute_open = marker_failure && rank == 1;
    io::WriteArchive("incomplete", layout, Record);
    amrex::Abort("Missed dataset failure");
  }
  CheckSizeFailure(layout);
  CheckPackedRecords(layout);
  CheckStateDriver(false);
  CheckStateDriver(true);
  auto validate = [] { io::ValidateDriver(io::Driver::Mpio); };
  validate();
  for (int i = 0; i < 2; ++i) {
    RejectOnAllRanks(Fault::Access, validate);
    for (auto mode : {Fault::Access, Fault::UserBlock, Fault::CloseAccess,
                      Fault::MarkerSpace}) {
      auto const path = fs::absolute("rejected" + std::to_string(i) + "-" +
                                     std::to_string(static_cast<int>(mode)));
      RejectOnAllRanks(
          mode, [&] { io::WriteArchive(path.string(), layout, Record); });
      LBM_TEST_CHECK(H5Fget_obj_count(H5F_OBJ_ALL, H5F_OBJ_FILE) == 0);
      if (pd::IOProcessor()) {
        LBM_TEST_CHECK(fs::is_directory(path) &&
                       !fs::exists(path / "Identity"));
        if (mode == Fault::CloseAccess || mode == Fault::MarkerSpace)
          LBM_TEST_CHECK(fs::is_regular_file(path / "Blocks.h5"));
        else
          LBM_TEST_CHECK(fs::is_empty(path));
      }
    }
  }

  injected = false;
  validate();
  auto const path = fs::absolute("recovered").string();
  io::WriteArchive(path, layout, Record);
  amrex::DistributionMapping const readers(
      amrex::Vector<int>{0, 0, 1, 1, 2, 2});
  int rows = 0;
  io::ReadRecordViews(path, io::RecordLayout(readers),
                      [&](int id, std::string_view data) {
                        // File order follows the writer ranks, not the IDs.
                        LBM_TEST_CHECK(id == 2 * rank + 1 - rows);
                        LBM_TEST_CHECK(data == Record(id));
                        ++rows;
                      });
  LBM_TEST_CHECK(rows == 2);
  if (rank == 1)
    LBM_TEST_CHECK(io::ReadBlock(path, 0) == Record(0));
  LBM_TEST_CHECK(!injected);
}
} // namespace

int main(int argc, char** argv) {
  bool const close_failure =
      argc == 2 && std::string_view(argv[1]) == "--fail-close";
  bool const marker_failure =
      argc == 2 && std::string_view(argv[1]) == "--fail-marker";
  amrex::Initialize(argc, argv, false);
  bool const report = pd::IOProcessor();
  try {
    Verify(close_failure, marker_failure);
  } catch (std::exception const& e) {
    amrex::Abort(e.what());
  }
  amrex::Finalize();
  if (report)
    std::puts("ARCHIVE_CONTRACT_OK");
}
