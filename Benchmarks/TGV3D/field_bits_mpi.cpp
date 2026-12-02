#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_Print.H>

#include <Driver.H>
#include <CasePackage.H>
#include <SolverInput.H>

#include <AMReX_ParmParse.H>

#include "TGVCase.H"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

std::vector<lbm3d::Population>
PackValidBox(lbm3d::DistributionFab const& distribution, int box_index) {
  for (amrex::MFIter mfi(distribution, false); mfi.isValid(); ++mfi) {
    if (mfi.index() != box_index) {
      continue;
    }
    auto const& fab = distribution[mfi];
    auto const& full = fab.box();
    auto const& valid = mfi.validbox();
    std::size_t const full_cells = static_cast<std::size_t>(full.numPts());
    std::size_t const count = full_cells * distribution.nComp();
    amrex::Gpu::PinnedVector<lbm3d::Population> host(count);
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, fab.dataPtr(),
                     fab.dataPtr() + count, host.begin());
    amrex::Gpu::streamSynchronizeAll();

    std::vector<lbm3d::Population> packed(
        static_cast<std::size_t>(valid.numPts()) * distribution.nComp());
    std::size_t const nx = full.length(0);
    std::size_t const plane = nx * full.length(1);
    std::size_t output = 0;
    for (int q = 0; q < distribution.nComp(); ++q) {
      for (int k = valid.smallEnd(2); k <= valid.bigEnd(2); ++k) {
        for (int j = valid.smallEnd(1); j <= valid.bigEnd(1); ++j) {
          std::size_t const offset = q * full_cells +
                                     (k - full.smallEnd(2)) * plane +
                                     (j - full.smallEnd(1)) * nx +
                                     (valid.smallEnd(0) - full.smallEnd(0));
          std::copy_n(host.data() + offset, valid.length(0),
                      packed.data() + output);
          output += valid.length(0);
        }
      }
    }
    AMREX_ALWAYS_ASSERT(output == packed.size());
    return packed;
  }
  amrex::Abort("Owned distribution box not found.");
  return {};
}

void StreamAllBoxes(lbm3d::DistributionFab const& distribution) {
  char const* fifo_path = std::getenv("LBM_FIELD_FIFO");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(fifo_path != nullptr,
                                   "LBM_FIELD_FIFO is required.");
  MPI_Comm const comm = amrex::ParallelContext::CommunicatorSub();
  int rank = -1;
  MPI_Comm_rank(comm, &rank);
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
      values = PackValidBox(distribution, index);
      AMREX_ALWAYS_ASSERT(values.size() == count);
    }
    if (rank == 0 && owners[index] != 0) {
      values.resize(count);
      MPI_Recv(values.data(), static_cast<int>(bytes), MPI_BYTE, owners[index],
               1500, comm, MPI_STATUS_IGNORE);
    } else if (rank != 0 && owners[index] == rank) {
      MPI_Send(values.data(), static_cast<int>(bytes), MPI_BYTE, 0, 1500, comm);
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

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    std::string package_path;
    bool const from_package =
        amrex::ParmParse("package").query("path", package_path);
    auto parameters = lbm3d::ReadSolverParameters();
    lbm3d::CaseDefinition definition;
    std::optional<lbm3d::GridLayout> grid_layout;
    if (from_package) {
      auto package = lbm3d::ReadCasePackage(package_path);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          parameters.nu == package.nu,
          "physics.nu must match the case package viscosity.");
      definition = std::move(package.definition);
      grid_layout = std::move(package.layout);
    } else {
      definition = tgv3d::MakeCaseDefinition();
    }
    lbm3d::Driver driver(parameters, std::move(definition),
                         std::move(grid_layout));
    driver.Run();
    StreamAllBoxes(driver.Solver().DistributionState());
  }
  amrex::Finalize();
}
