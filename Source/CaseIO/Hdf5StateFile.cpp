#include "StateFile.H"
#include <AMReX_BLProfiler.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <hdf5.h>
#include <algorithm>
#include <climits>
#include <limits>
#include <stdexcept>

#ifndef H5_HAVE_PARALLEL
#error "AMReX checkpoints require parallel HDF5"
#endif

namespace lbm3d::case_io {
namespace {
namespace mpi = amrex::ParallelDescriptor;

// The MPI file and dataset are collective. A failed metadata call must abort
// the communicator before any process enters a different collective.
void Metadata(bool ok, std::string const& name) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      ok, "Invalid or unavailable parallel HDF5 checkpoint " + name);
}

void Transfer(hid_t dataset, hid_t space, hid_t type, hid_t dxpl,
              MPI_Offset offset, std::string& data) {
  auto width = H5Tget_size(type);
  if (!width || offset < 0 || offset % width || data.size() % width)
    throw std::runtime_error("Unaligned HDF5 AA range");
  for (std::size_t done = 0; done < data.size();) {
    hsize_t start = (offset + done) / width;
    hsize_t count =
        std::min<std::size_t>((data.size() - done) / width, INT_MAX / width);
    if (H5Sselect_hyperslab(space, H5S_SELECT_SET, &start, nullptr, &count,
                            nullptr) < 0)
      throw std::runtime_error("Invalid AA hyperslab");
    hid_t memory = H5Screate_simple(1, &count, nullptr);
    if (memory < 0)
      throw std::runtime_error("Cannot allocate AA memory dataspace");
    auto* buffer = data.data() + done;
    auto status = H5Dread(dataset, type, memory, space, dxpl, buffer);
    if (H5Sclose(memory) < 0 || status < 0)
      throw std::runtime_error("HDF5 AA block transfer failed");
    done += count * width;
  }
}
} // namespace

void ReadHdf5V1(StateStorage storage, std::string const& path,
                StateOperation const& operation) {
  BL_PROFILE("LBM.ReadHdf5V1");
  auto name = path + "/State.h5";
  hid_t type =
      storage == StateStorage::Hdf5Float ? H5T_NATIVE_FLOAT : H5T_NATIVE_DOUBLE;
  auto width = H5Tget_size(type);
  hid_t access = H5Pcreate(H5P_FILE_ACCESS);
  Metadata(access >= 0 && H5Pset_fapl_mpio(access, mpi::Communicator(),
                                           MPI_INFO_NULL) >= 0,
           name);
  hid_t file = H5Fopen(name.c_str(), H5F_ACC_RDONLY, access);
  Metadata(file >= 0 && H5Pclose(access) >= 0, name);
  hid_t space, dataset;
  hsize_t length = 0;
  dataset = H5Dopen2(file, "AA", H5P_DEFAULT);
  Metadata(dataset >= 0, name);
  space = H5Dget_space(dataset);
  hid_t stored = H5Dget_type(dataset);
  Metadata(space >= 0 && stored >= 0 && H5Tequal(type, stored) > 0 &&
               H5Sget_simple_extent_ndims(space) == 1 &&
               H5Sget_simple_extent_dims(space, &length, nullptr) == 1 &&
               length > 0 &&
               length <= std::numeric_limits<MPI_Offset>::max() / width &&
               H5Tclose(stored) >= 0,
           name);

  // Owners have different box counts. Independent hyperslabs allow empty
  // ranks to skip transfers while every rank still participates in close.
  hid_t dxpl = H5Pcreate(H5P_DATASET_XFER);
  Metadata(dxpl >= 0 && H5Pset_dxpl_mpio(dxpl, H5FD_MPIO_INDEPENDENT) >= 0,
           name);
  int failed = 0;
  try {
    operation(length * width, [&](MPI_Offset offset, std::string& data) {
      Transfer(dataset, space, type, dxpl, offset, data);
    });
  } catch (std::exception const& error) {
    amrex::AllPrint() << error.what() << '\n';
    failed = 1;
  }
  failed |= H5Pclose(dxpl) < 0;
  failed |= H5Sclose(space) < 0;
  failed |= H5Dclose(dataset) < 0;
  failed |= H5Fclose(file) < 0;
  mpi::ReduceIntMax(failed);
  if (failed)
    throw std::runtime_error("Parallel HDF5 transfer failed for " + name);
}
} // namespace lbm3d::case_io
