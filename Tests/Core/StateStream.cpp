#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_Print.H>

#include <LBM3D.H>

#include <mpi.h>

#include "StateStream.H"
#include "ValidBoxPack.H"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace lbm3d {
namespace {

void StreamAllBoxes(lbm3d::DistributionFab const& distribution) {
  char const* fifo_path = std::getenv("LBM_FIELD_FIFO");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(fifo_path != nullptr,
                                   "LBM_FIELD_FIFO is required.");
  MPI_Comm const comm = amrex::ParallelContext::CommunicatorSub();
  int rank = -1;
  BL_MPI_REQUIRE(MPI_Comm_rank(comm, &rank));
  std::FILE* stream = nullptr;
  if (rank == 0) {
    stream = std::fopen(fifo_path, "wb");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(stream != nullptr,
                                     "Cannot open LBM_FIELD_FIFO.");
  }
  amrex::Gpu::streamSynchronizeAll();
  auto const& boxes = distribution.boxArray();
  auto const& owners = distribution.DistributionMap();
  amrex::Long cells = 0;
  for (int index = 0; index < boxes.size(); ++index) {
    std::size_t const count =
        static_cast<std::size_t>(boxes[index].numPts()) * distribution.nComp();
    std::size_t const bytes = count * sizeof(lbm3d::Population);
    AMREX_ALWAYS_ASSERT(bytes <= std::numeric_limits<int>::max());
    std::vector<lbm3d::Population> values;
    if (owners[index] == rank) {
      values = test::PackValidBox<lbm3d::Population>(distribution, index);
      AMREX_ALWAYS_ASSERT(values.size() == count);
    }
    if (rank == 0 && owners[index] != 0) {
      values.resize(count);
      BL_MPI_REQUIRE(MPI_Recv(values.data(), static_cast<int>(bytes), MPI_BYTE,
                              owners[index], 1500, comm, MPI_STATUS_IGNORE));
    } else if (rank != 0 && owners[index] == rank) {
      BL_MPI_REQUIRE(MPI_Send(values.data(), static_cast<int>(bytes), MPI_BYTE,
                              0, 1500, comm));
    }
    if (rank == 0) {
      std::size_t const written = std::fwrite(values.data(), 1, bytes, stream);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(written == bytes,
                                       "Failed to stream distribution bytes.");
      cells += boxes[index].numPts();
    }
  }
  if (rank == 0) {
    AMREX_ALWAYS_ASSERT(std::fclose(stream) == 0);
    amrex::Print() << "FIELD_BITS_MPI cells=" << cells << " bytes="
                   << cells * distribution.nComp() * sizeof(lbm3d::Population)
                   << '\n';
  }
}

} // namespace

void StreamStateToFifo(LBM3D const& solver) {
  StreamAllBoxes(solver.DistributionState());
}

} // namespace lbm3d
