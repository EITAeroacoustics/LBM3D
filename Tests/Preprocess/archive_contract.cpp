// Linux CPU contract. Run with three ranks in a fresh temporary directory.
#include "TestCheck.H"
#include <ArchiveCollectives.H>
#include <BlockArchive.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <hdf5.h>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
namespace pd = amrex::ParallelDescriptor;
namespace io = lbm3d::case_io;
namespace fs = std::filesystem;

// The linker redirects only this test executable. Background workers,
// startup and shutdown always see the real level.
thread_local bool leave_dataset_open = false;
thread_local bool weak = false;
thread_local bool fail_mpio = false;
thread_local bool injected = false;
} // namespace

extern "C" herr_t __real_H5Dclose(hid_t);
extern "C" herr_t __wrap_H5Dclose(hid_t dataset) {
  // Deliberately retain a live object on the empty rank. Returning an error
  // after a successful close would not exercise this failure mode.
  if (leave_dataset_open)
    return -1;
  return __real_H5Dclose(dataset);
}

extern "C" int __real_MPI_Query_thread(int*);
extern "C" int __wrap_MPI_Query_thread(int* level) {
  int const status = __real_MPI_Query_thread(level);
  if (weak && status == MPI_SUCCESS && *level == MPI_THREAD_MULTIPLE) {
    *level = MPI_THREAD_SERIALIZED;
    injected = true;
  }
  return status;
}

extern "C" herr_t __real_H5Pset_fapl_mpio(hid_t, MPI_Comm, MPI_Info);
extern "C" herr_t __wrap_H5Pset_fapl_mpio(hid_t access, MPI_Comm comm,
                                          MPI_Info info) {
  // The real setup can duplicate a communicator. All ranks must enter.
  auto const status = __real_H5Pset_fapl_mpio(access, comm, info);
  if (fail_mpio && status >= 0) {
    injected = true;
    return -1;
  }
  return status;
}

namespace {
template <class Operation>
void RejectOnAllRanks(io::Driver driver, Operation run) {
  bool rejected = false;
  weak = driver == io::Driver::Subfiling && pd::MyProc() == 1;
  fail_mpio = driver == io::Driver::Mpio && pd::MyProc() == 1;
  injected = false;
  try {
    run();
  } catch (std::runtime_error const& e) {
    auto const text =
        driver == io::Driver::Mpio ? "MPIO" : "MPI_THREAD_MULTIPLE";
    rejected = std::string_view(e.what()).find(text) != std::string_view::npos;
  }
  weak = fail_mpio = false;
  LBM_TEST_CHECK(injected == (pd::MyProc() == 1));
  LBM_TEST_CHECK(rejected);
}

std::string Record(int id) {
  return std::string(id + 1, '\0') + std::to_string(id);
}

void Verify(bool close_failure) {
  LBM_TEST_CHECK(pd::NProcs() == 3);
  int const rank = pd::MyProc();
  for (int bit = 0; bit < 64; ++bit) {
    auto const mask = std::uint64_t{1} << bit;
    // One copy of the bit and two copies of every complementary bit.
    auto const value = rank == bit % 3 ? mask : ~mask;
    LBM_TEST_CHECK(io::GlobalXor(value) == mask);
  }

  // Rank one has no rows to write but must veto the collective open.
  amrex::DistributionMapping const owners(amrex::Vector<int>{2, 0, 2, 0, 2, 0});
  io::RecordLayout const layout(owners);
  if (close_failure) {
    leave_dataset_open = rank == 1;
    io::WriteArchive("incomplete", layout, Record);
    amrex::Abort("Missed dataset failure");
  }
  auto validate = [] { io::ValidateDriver(io::Driver::Mpio); };
  validate();
  bool mixed = false;
  try {
    io::ValidateDriver(rank == 1 ? io::Driver::Subfiling : io::Driver::Mpio);
  } catch (std::runtime_error const& error) {
    mixed = std::string_view(error.what()).find("Inconsistent") !=
            std::string_view::npos;
  }
  LBM_TEST_CHECK(mixed);
#if defined(H5_HAVE_SUBFILING_VFD) && !defined(LBM_DISABLE_SUBFILING)
  auto const validate_split = [] { io::ValidateDriver(io::Driver::Subfiling); };
  validate_split();
  for (int i = 0; i < 2; ++i)
    RejectOnAllRanks(io::Driver::Subfiling, validate_split);
#endif
  for (int i = 0; i < 2; ++i) {
    RejectOnAllRanks(io::Driver::Mpio, validate);
    auto const path = fs::absolute("rejected" + std::to_string(i));
    RejectOnAllRanks(io::Driver::Mpio,
                     [&] { io::WriteArchive(path.string(), layout, Record); });
    if (pd::IOProcessor())
      LBM_TEST_CHECK(fs::is_directory(path) && fs::is_empty(path));
  }

  // No direct query from either the MPIO preflight or its read/write paths.
  weak = true;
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
  weak = false;
  LBM_TEST_CHECK(!injected);
}
} // namespace

int main(int argc, char** argv) {
  bool const close_failure =
      argc == 2 && std::string_view(argv[1]) == "--fail-close";
  amrex::Initialize(argc, argv, false);
  bool const report = pd::IOProcessor();
  try {
    Verify(close_failure);
  } catch (std::exception const& e) {
    amrex::Abort(e.what());
  }
  amrex::Finalize();
  if (report)
    std::puts("ARCHIVE_CONTRACT_OK");
}
