#ifndef LBM3D_REFINEMENT_FIELD_STREAM_H_
#define LBM3D_REFINEMENT_FIELD_STREAM_H_

#include <LBM3D.H>
#include <PhysicalPopulations.H>

#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <mpi.h>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <vector>

namespace lbm3d::test {

template <typename Value, typename FabArray>
std::vector<Value> PackValidBox(FabArray const& distribution, int box_index) {
  for (amrex::MFIter mfi(distribution, false); mfi.isValid(); ++mfi) {
    if (mfi.index() != box_index) {
      continue;
    }
    auto const& fab = distribution[mfi];
    auto const& full = fab.box();
    auto const& valid = mfi.validbox();
    std::size_t const full_cells = static_cast<std::size_t>(full.numPts());
    amrex::Gpu::PinnedVector<Value> host(full_cells * distribution.nComp());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, fab.dataPtr(),
                     fab.dataPtr() + host.size(), host.begin());
    amrex::Gpu::streamSynchronizeAll();

    std::vector<Value> packed(static_cast<std::size_t>(valid.numPts()) *
                              distribution.nComp());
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
  amrex::Abort("Owned refinement distribution box not found.");
  return {};
}

template <typename Value, typename FabArray>
amrex::Long StreamLevel(std::FILE* stream, FabArray const& distribution,
                        bool write_boxes) {
  MPI_Comm const comm = amrex::ParallelContext::CommunicatorSub();
  int rank = -1;
  BL_MPI_REQUIRE(MPI_Comm_rank(comm, &rank));
  auto const& boxes = distribution.boxArray();
  auto const& owners = distribution.DistributionMap();
  amrex::Long cells = 0;
  if (rank == 0 && write_boxes) {
    int const box_count = boxes.size();
    AMREX_ALWAYS_ASSERT(std::fwrite(&box_count, sizeof(int), 1, stream) == 1);
  }
  for (int box_index = 0; box_index < boxes.size(); ++box_index) {
    std::size_t const count =
        static_cast<std::size_t>(boxes[box_index].numPts()) *
        distribution.nComp();
    std::size_t const bytes = count * sizeof(Value);
    AMREX_ALWAYS_ASSERT(bytes <= std::numeric_limits<int>::max());
    std::vector<Value> values;
    if (owners[box_index] == rank) {
      values = PackValidBox<Value>(distribution, box_index);
      AMREX_ALWAYS_ASSERT(values.size() == count);
    }
    if (rank == 0 && owners[box_index] != 0) {
      values.resize(count);
      BL_MPI_REQUIRE(MPI_Recv(values.data(), static_cast<int>(bytes), MPI_BYTE,
                              owners[box_index], 1600, comm,
                              MPI_STATUS_IGNORE));
    } else if (rank != 0 && owners[box_index] == rank) {
      BL_MPI_REQUIRE(MPI_Send(values.data(), static_cast<int>(bytes), MPI_BYTE,
                              0, 1600, comm));
    }
    if (rank == 0) {
      if (write_boxes) {
        int bounds[6];
        for (int d = 0; d < 3; ++d) {
          bounds[d] = boxes[box_index].smallEnd(d);
          bounds[3 + d] = boxes[box_index].bigEnd(d);
        }
        AMREX_ALWAYS_ASSERT(std::fwrite(bounds, sizeof(int), 6, stream) == 6);
      }
      AMREX_ALWAYS_ASSERT(std::fwrite(values.data(), 1, bytes, stream) ==
                          bytes);
      cells += boxes[box_index].numPts();
    }
  }
  return cells;
}

inline void StreamCompositeField(LBM3D const& coarse, LBM3D const& fine) {
  char const* fifo_path = std::getenv("LBM_REFINEMENT_FIELD_FIFO");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(fifo_path != nullptr,
                                   "LBM_REFINEMENT_FIELD_FIFO is required.");
  MPI_Comm const comm = amrex::ParallelContext::CommunicatorSub();
  int rank = -1;
  BL_MPI_REQUIRE(MPI_Comm_rank(comm, &rank));
  std::FILE* stream = nullptr;
  if (rank == 0) {
    stream = std::fopen(fifo_path, "wb");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(stream != nullptr,
                                     "Cannot open refinement field FIFO.");
  }
  amrex::Gpu::streamSynchronizeAll();
  amrex::Long const coarse_cells =
      StreamLevel<Population>(stream, coarse.DistributionState(), false);
  amrex::Long const fine_cells =
      StreamLevel<Population>(stream, fine.DistributionState(), false);
  if (rank == 0) {
    AMREX_ALWAYS_ASSERT(std::fclose(stream) == 0);
    amrex::Print() << "REFINEMENT_FIELD_BITS coarse_cells=" << coarse_cells
                   << " fine_cells=" << fine_cells << " bytes="
                   << (coarse_cells + fine_cells) * d3q19::ndir *
                          sizeof(Population)
                   << '\n';
  }
}

inline amrex::MultiFab MakeMacros(LBM3D const& solver) {
  auto const& distribution = solver.DistributionState();
  amrex::MultiFab macros(distribution.boxArray(),
                         distribution.DistributionMap(), 4, 0);
  auto const reader = solver.MakePhysicalPopulationReader();
  for (amrex::MFIter mfi(macros, false); mfi.isValid(); ++mfi) {
    auto output = macros.array(mfi);
    auto const stored = distribution.const_array(mfi);
    amrex::ParallelFor(
        mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
          auto const moments = reader.ReadMoments(stored, i, j, k);
          output(i, j, k, 0) = moments.rho;
          output(i, j, k, 1) = moments.ux;
          output(i, j, k, 2) = moments.uy;
          output(i, j, k, 3) = moments.uz;
        });
  }
  amrex::Gpu::streamSynchronizeAll();
  return macros;
}

inline void StreamMacroscopicFields(LBM3D const& coarse,
                                    LBM3D const* fine = nullptr) {
  char const* fifo_path = std::getenv("LBM_REFINEMENT_MACRO_FIFO");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(fifo_path != nullptr,
                                   "LBM_REFINEMENT_MACRO_FIFO is required.");
  MPI_Comm const comm = amrex::ParallelContext::CommunicatorSub();
  int rank = -1;
  BL_MPI_REQUIRE(MPI_Comm_rank(comm, &rank));
  std::FILE* stream = nullptr;
  if (rank == 0) {
    stream = std::fopen(fifo_path, "wb");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(stream != nullptr,
                                     "Cannot open refinement macro FIFO.");
  }
  auto coarse_macros = MakeMacros(coarse);
  amrex::Long const coarse_cells =
      StreamLevel<amrex::Real>(stream, coarse_macros, true);
  amrex::Long fine_cells = 0;
  if (fine != nullptr) {
    auto fine_macros = MakeMacros(*fine);
    fine_cells = StreamLevel<amrex::Real>(stream, fine_macros, true);
  }
  if (rank == 0) {
    AMREX_ALWAYS_ASSERT(std::fclose(stream) == 0);
    amrex::Print() << "REFINEMENT_MACRO_STREAM coarse_cells=" << coarse_cells
                   << " fine_cells=" << fine_cells << '\n';
  }
}

inline void StreamHierarchyField(std::vector<LBM3D const*> const& levels) {
  char const* fifo_path = std::getenv("LBM_REFINEMENT_FIELD_FIFO");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(fifo_path != nullptr,
                                   "LBM_REFINEMENT_FIELD_FIFO is required.");
  int rank = -1;
  BL_MPI_REQUIRE(
      MPI_Comm_rank(amrex::ParallelContext::CommunicatorSub(), &rank));
  std::FILE* stream = nullptr;
  if (rank == 0) {
    stream = std::fopen(fifo_path, "wb");
    AMREX_ALWAYS_ASSERT(stream != nullptr);
  }
  amrex::Gpu::streamSynchronizeAll();
  amrex::Long total_cells = 0;
  std::ostringstream cell_counts;
  for (std::size_t level = 0; level < levels.size(); ++level) {
    amrex::Long const cells = StreamLevel<Population>(
        stream, levels[level]->DistributionState(), false);
    total_cells += cells;
    if (rank == 0) {
      cell_counts << (level == 0 ? "" : ",") << cells;
    }
  }
  if (rank == 0) {
    AMREX_ALWAYS_ASSERT(std::fclose(stream) == 0);
    amrex::Print() << "HIERARCHY_FIELD_BITS levels=" << levels.size()
                   << " cells=" << cell_counts.str() << " bytes="
                   << total_cells * d3q19::ndir * sizeof(Population) << '\n';
  }
}

inline void StreamHierarchyMacros(std::vector<LBM3D const*> const& levels) {
  char const* fifo_path = std::getenv("LBM_REFINEMENT_MACRO_FIFO");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(fifo_path != nullptr,
                                   "LBM_REFINEMENT_MACRO_FIFO is required.");
  int rank = -1;
  BL_MPI_REQUIRE(
      MPI_Comm_rank(amrex::ParallelContext::CommunicatorSub(), &rank));
  std::FILE* stream = nullptr;
  if (rank == 0) {
    stream = std::fopen(fifo_path, "wb");
    AMREX_ALWAYS_ASSERT(stream != nullptr);
  }
  std::ostringstream cell_counts;
  for (std::size_t level = 0; level < levels.size(); ++level) {
    auto macros = MakeMacros(*levels[level]);
    amrex::Long const cells = StreamLevel<amrex::Real>(stream, macros, true);
    if (rank == 0) {
      cell_counts << (level == 0 ? "" : ",") << cells;
    }
  }
  if (rank == 0) {
    AMREX_ALWAYS_ASSERT(std::fclose(stream) == 0);
    amrex::Print() << "HIERARCHY_MACRO_STREAM levels=" << levels.size()
                   << " cells=" << cell_counts.str() << '\n';
  }
}

} // namespace lbm3d::test

#endif
