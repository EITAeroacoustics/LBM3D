#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MFIter.H>
#include <AMReX_Print.H>

#include <Driver.H>
#include <SolverInput.H>

#include "TGVCase.H"

#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace {

// Test-only canonical stream: each FAB in MFIter order, then q, k, j, i.
// Only valid cells reach the pipe; no full field is written to disk.
void StreamValidPopulations(lbm3d::DistributionFab const& distribution,
                            std::FILE* stream) {
  amrex::Gpu::streamSynchronizeAll();
  amrex::Long cells = 0;
  for (amrex::MFIter mfi(distribution, false); mfi.isValid(); ++mfi) {
    auto const& fab = distribution[mfi];
    auto const& full = fab.box();
    auto const& valid = mfi.validbox();
    std::size_t const full_cells = static_cast<std::size_t>(full.numPts());
    std::size_t const count = full_cells * distribution.nComp();
    amrex::Gpu::PinnedVector<lbm3d::Population> host(count);
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, fab.dataPtr(),
                     fab.dataPtr() + count, host.begin());
    amrex::Gpu::streamSynchronizeAll();

    std::size_t const nx = full.length(0);
    std::size_t const plane = nx * full.length(1);
    int const row_length = valid.length(0);
    for (int q = 0; q < distribution.nComp(); ++q) {
      for (int k = valid.smallEnd(2); k <= valid.bigEnd(2); ++k) {
        for (int j = valid.smallEnd(1); j <= valid.bigEnd(1); ++j) {
          std::size_t const offset = q * full_cells +
                                     (k - full.smallEnd(2)) * plane +
                                     (j - full.smallEnd(1)) * nx +
                                     (valid.smallEnd(0) - full.smallEnd(0));
          std::size_t const written =
              std::fwrite(host.data() + offset, sizeof(lbm3d::Population),
                          row_length, stream);
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
              written == static_cast<std::size_t>(row_length),
              "Failed to stream valid distribution bytes.");
        }
      }
    }
    cells += valid.numPts();
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::fflush(stream) == 0,
                                   "Failed to flush distribution stream.");
  amrex::Print() << "FIELD_BITS cells=" << cells
                 << " populations=" << cells * distribution.nComp() << " bytes="
                 << cells * distribution.nComp() * sizeof(lbm3d::Population)
                 << '\n';
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    char const* descriptor = std::getenv("LBM_FIELD_STREAM_FD");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(descriptor != nullptr,
                                     "LBM_FIELD_STREAM_FD is required.");
    char* end = nullptr;
    long const fd = std::strtol(descriptor, &end, 10);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        *end == '\0' && fd >= 3,
        "LBM_FIELD_STREAM_FD must be an open file descriptor >= 3.");
    std::FILE* stream = ::fdopen(static_cast<int>(fd), "wb");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(stream != nullptr,
                                     "Cannot open LBM_FIELD_STREAM_FD.");

    lbm3d::Driver driver(lbm3d::ReadSolverParameters(),
                         tgv3d::MakeCaseDefinition());
    driver.Run();
    StreamValidPopulations(driver.Solver().DistributionState(), stream);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::fclose(stream) == 0,
                                     "Failed to close distribution stream.");
  }
  amrex::Finalize();
}
