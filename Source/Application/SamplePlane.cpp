#include "ScientificOutput.H"
#include "SamplePlane.H"
#include "StagedTextFile.H"

#include <LBM3D.H>
#include <Moments.H>
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>
#include <AMReX_BoxList.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Print.H>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <fstream>
#include <iomanip>
#include <limits>
#include <vector>

namespace lbm3d {

namespace {

enum class PlaneArray { Density, Velocity, RefinementLevel };

int RowsPerChunk(int plane_width) {
  constexpr int max_rows = 64;
  constexpr int target_points = 65536;
  return std::max(1, std::min(max_rows, target_points / plane_width));
}

} // namespace

void WriteSamplePlane(LBM3D const& solver, int axis, int cell_index,
                      std::string const& path) {
  auto const& domain = solver.DomainGeometry().Domain();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      axis >= 0 && axis < 3 && cell_index >= domain.smallEnd(axis) &&
          cell_index <= domain.bigEnd(axis),
      "Sample plane axis or cell index lies outside the domain.");
  int const d0 = axis == 0 ? 1 : 0;
  int const d1 = axis == 2 ? 1 : 2;
  if (path.ends_with(".pvtu") || IsScientificOutput(path))
    return WriteNativePlane({&solver}, {}, axis, cell_index, path);
  int const n0 = domain.length(d0);
  int const n1 = domain.length(d1);
  int const rows_per_chunk = RowsPerChunk(n0);
  std::size_t const capacity =
      static_cast<std::size_t>(n0) * std::min(n1, rows_per_chunk);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      capacity <= static_cast<std::size_t>(std::numeric_limits<int>::max() / 4),
      "Sample plane row chunk exceeds the MPI count limit.");
  std::vector<amrex::Real> host(4 * capacity);
  amrex::Gpu::DeviceVector<amrex::Real> device(host.size());
  auto const& distribution = solver.DistributionState();
  auto const physical = solver.MakePhysicalPopulationReader();
  auto const lo = domain.smallEnd();
  MPI_Comm const comm = amrex::ParallelContext::CommunicatorSub();
  int rank = -1;
  BL_MPI_REQUIRE(MPI_Comm_rank(comm, &rank));
  StagedTextFile staged;
  auto& output = staged.Stream();
  if (rank == 0) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        staged.Create(path + ".partial"),
        "Cannot reserve sample plane output: " + path + ".partial");
    output << "i,j,k,rho,ux,uy,uz\n" << std::setprecision(17);
  }
  for (int row_begin = 0; row_begin < n1; row_begin += rows_per_chunk) {
    int const row_end = std::min(n1, row_begin + rows_per_chunk);
    std::size_t const chunk_points =
        static_cast<std::size_t>(n0) * (row_end - row_begin);
    std::fill_n(host.begin(), 4 * chunk_points, amrex::Real(0.0));
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, host.begin(),
                     host.begin() + 4 * chunk_points, device.begin());
    amrex::Gpu::streamSynchronizeAll();
    auto* values = device.data();
    for (amrex::MFIter mfi(distribution, false); mfi.isValid(); ++mfi) {
      amrex::Box slice = mfi.validbox();
      if (cell_index < slice.smallEnd(axis) ||
          cell_index > slice.bigEnd(axis) ||
          lo[d1] + row_begin > slice.bigEnd(d1) ||
          lo[d1] + row_end - 1 < slice.smallEnd(d1)) {
        continue;
      }
      slice.setSmall(axis, cell_index);
      slice.setBig(axis, cell_index);
      slice.setSmall(d1, std::max(slice.smallEnd(d1), lo[d1] + row_begin));
      slice.setBig(d1, std::min(slice.bigEnd(d1), lo[d1] + row_end - 1));
      auto const f = distribution[mfi].const_array();
      int const local_box = distribution.localindex(mfi.index());
      amrex::ParallelFor(
          slice, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            int const coord[3] = {i, j, k};
            std::size_t const index =
                (coord[d0] - lo[d0]) +
                static_cast<std::size_t>(n0) * (coord[d1] - lo[d1] - row_begin);
            auto const macro = physical.ReadMoments(f, local_box, i, j, k);
            values[index] = macro.rho;
            values[chunk_points + index] = macro.ux;
            values[2 * chunk_points + index] = macro.uy;
            values[3 * chunk_points + index] = macro.uz;
          });
    }
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, device.begin(),
                     device.begin() + 4 * chunk_points, host.begin());
    amrex::Gpu::streamSynchronizeAll();
    BL_MPI_REQUIRE(
        MPI_Reduce(rank == 0 ? MPI_IN_PLACE : host.data(), host.data(),
                   static_cast<int>(4 * chunk_points),
                   amrex::ParallelDescriptor::Mpi_typemap<amrex::Real>::type(),
                   MPI_SUM, 0, comm));
    if (rank == 0) {
      for (int b = row_begin; b < row_end; ++b) {
        for (int a = 0; a < n0; ++a) {
          int coord[3] = {lo[0], lo[1], lo[2]};
          coord[axis] = cell_index;
          coord[d0] += a;
          coord[d1] += b;
          std::size_t const index =
              a + static_cast<std::size_t>(n0) * (b - row_begin);
          output << coord[0] << ',' << coord[1] << ',' << coord[2] << ','
                 << host[index] << ',' << host[chunk_points + index] << ','
                 << host[2 * chunk_points + index] << ','
                 << host[3 * chunk_points + index] << '\n';
        }
      }
    }
  }
  if (rank == 0) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        staged.Finish(path),
        "Cannot publish sample plane output: " + path +
            "; check for existing files, free space and permissions.");
  }
}

void WriteSamplePlane(std::vector<LBM3D const*> const& levels,
                      std::vector<amrex::BoxArray> const& covered_regions,
                      int axis, int cell_index, std::string const& path) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      levels.size() >= 2 && covered_regions.size() + 1 == levels.size(),
      "Composite sample plane requires one covered region per parent level.");
  auto const& fine_geometry = levels.back()->DomainGeometry();
  auto const& fine_domain = fine_geometry.Domain();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      axis >= 0 && axis < 3 && cell_index >= fine_domain.smallEnd(axis) &&
          cell_index <= fine_domain.bigEnd(axis),
      "Composite sample plane index lies outside the finest domain.");
  if (path.ends_with(".pvtu") || IsScientificOutput(path))
    return WriteNativePlane(levels, covered_regions, axis, cell_index, path);
  int const d0 = axis == 0 ? 1 : 0;
  int const d1 = axis == 2 ? 1 : 2;
  int const n0 = fine_domain.length(d0);
  int const n1 = fine_domain.length(d1);
  std::size_t const points = static_cast<std::size_t>(n0) * n1;

  MPI_Comm const comm = amrex::ParallelContext::CommunicatorSub();
  int rank = -1;
  BL_MPI_REQUIRE(MPI_Comm_rank(comm, &rank));
  std::array<int, 3> dimensions{fine_domain.length(0), fine_domain.length(1),
                                fine_domain.length(2)};
  dimensions[axis] = 1;
  std::array<amrex::Real, 3> origin{};
  for (int d = 0; d < 3; ++d) {
    origin[d] = fine_geometry.ProbLo(d) +
                (d == axis ? cell_index - fine_domain.smallEnd(d) + 0.5 : 0.5) *
                    fine_geometry.CellSize(d);
  }
  std::ofstream output;
  if (rank == 0) {
    output.open(path);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        output.good(), "Cannot open composite sample plane output: " + path +
                           "; check the directory and permissions.");
    output << "# vtk DataFile Version 3.0\n"
           << "LBM3D composite macroscopic plane\n"
           << "ASCII\nDATASET STRUCTURED_POINTS\n"
           << std::setprecision(17) << "DIMENSIONS " << dimensions[0] << ' '
           << dimensions[1] << ' ' << dimensions[2] << "\nORIGIN " << origin[0]
           << ' ' << origin[1] << ' ' << origin[2] << "\nSPACING "
           << fine_geometry.CellSize(0) << ' ' << fine_geometry.CellSize(1)
           << ' ' << fine_geometry.CellSize(2) << "\nPOINT_DATA " << points
           << "\n";
  }

  // Stream rows to keep staging near 65,536 points, or one row for a wider
  // plane. VTK groups scalar and vector arrays, so repeat the chunks for each
  // output array.
  int const rows_per_chunk = RowsPerChunk(n0);
  std::size_t const capacity =
      static_cast<std::size_t>(n0) * std::min(n1, rows_per_chunk);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      capacity <= static_cast<std::size_t>(std::numeric_limits<int>::max() / 3),
      "Composite sample plane row chunk exceeds the MPI count limit.");
  std::vector<amrex::Real> host_values(3 * capacity);
  std::vector<int> host_levels(capacity);
  std::vector<int> host_owners(capacity);
  amrex::Gpu::DeviceVector<amrex::Real> device_values(host_values.size());
  amrex::Gpu::DeviceVector<int> device_levels(capacity);
  amrex::Gpu::DeviceVector<int> device_owners(capacity);
  int const finest_level = static_cast<int>(levels.size()) - 1;
  std::array<PlaneArray, 3> const arrays{
      PlaneArray::Density, PlaneArray::Velocity, PlaneArray::RefinementLevel};
  for (PlaneArray const output_array : arrays) {
    int const value_components = output_array == PlaneArray::Density    ? 1
                                 : output_array == PlaneArray::Velocity ? 3
                                                                        : 0;
    if (rank == 0) {
      output << (output_array == PlaneArray::Density
                     ? "SCALARS rho double 1\nLOOKUP_TABLE default\n"
                 : output_array == PlaneArray::Velocity
                     ? "VECTORS velocity double\n"
                     : "SCALARS refinement_level int 1\nLOOKUP_TABLE "
                       "default\n");
    }
    for (int row_begin = 0; row_begin < n1; row_begin += rows_per_chunk) {
      int const row_end = std::min(n1, row_begin + rows_per_chunk);
      std::size_t const chunk_points =
          static_cast<std::size_t>(n0) * (row_end - row_begin);
      if (value_components > 0) {
        std::fill_n(host_values.begin(), value_components * chunk_points,
                    amrex::Real(0.0));
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, host_values.begin(),
                         host_values.begin() + value_components * chunk_points,
                         device_values.begin());
      }
      if (output_array == PlaneArray::RefinementLevel) {
        std::fill_n(host_levels.begin(), chunk_points, 0);
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, host_levels.begin(),
                         host_levels.begin() + chunk_points,
                         device_levels.begin());
      }
      if (output_array == PlaneArray::Density) {
        std::fill_n(host_owners.begin(), chunk_points, 0);
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, host_owners.begin(),
                         host_owners.begin() + chunk_points,
                         device_owners.begin());
      }
      amrex::Gpu::streamSynchronizeAll();
      auto* values = device_values.data();
      auto* resolution = device_levels.data();
      auto* owners = device_owners.data();

      for (int level = 0; level < levels.size(); ++level) {
        auto const& solver = *levels[level];
        auto const& domain = solver.DomainGeometry().Domain();
        auto const& distribution = solver.DistributionState();
        int const ratio = 1 << (finest_level - level);
        int const plane_index =
            domain.smallEnd(axis) +
            (cell_index - fine_domain.smallEnd(axis)) / ratio;
        int const level_row_begin = domain.smallEnd(d1) + row_begin / ratio;
        int const level_row_end = domain.smallEnd(d1) + (row_end - 1) / ratio;
        auto const physical = solver.MakePhysicalPopulationReader();
        amrex::IntVect const domain_lo = domain.smallEnd();
        for (amrex::MFIter mfi(distribution, false); mfi.isValid(); ++mfi) {
          amrex::Box slice = mfi.validbox();
          if (plane_index < slice.smallEnd(axis) ||
              plane_index > slice.bigEnd(axis) ||
              level_row_begin > slice.bigEnd(d1) ||
              level_row_end < slice.smallEnd(d1)) {
            continue;
          }
          slice.setSmall(axis, plane_index);
          slice.setBig(axis, plane_index);
          slice.setSmall(d1, std::max(slice.smallEnd(d1), level_row_begin));
          slice.setBig(d1, std::min(slice.bigEnd(d1), level_row_end));
          auto const field = distribution[mfi].const_array();
          int const local_box = distribution.localindex(mfi.index());
          amrex::BoxList visible;
          if (level < covered_regions.size()) {
            covered_regions[level].complementIn(visible, slice);
          } else {
            visible.push_back(slice);
          }
          for (amrex::Box const& cells : visible) {
            amrex::ParallelFor(
                cells, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                  int const cell[3] = {i, j, k};
                  Moments macro{};
                  if (output_array != PlaneArray::RefinementLevel) {
                    macro = physical.ReadMoments(field, local_box, i, j, k);
                  }
                  int const first0 = (cell[d0] - domain_lo[d0]) * ratio;
                  int const first1 = (cell[d1] - domain_lo[d1]) * ratio;
                  for (int b = 0; b < ratio; ++b) {
                    int const row = first1 + b;
                    if (row < row_begin || row >= row_end) {
                      continue;
                    }
                    for (int a = 0; a < ratio; ++a) {
                      std::size_t const pixel =
                          first0 + a +
                          static_cast<std::size_t>(n0) * (row - row_begin);
                      if (output_array == PlaneArray::Density) {
                        values[pixel] = macro.rho;
                        owners[pixel] = 1;
                      } else if (output_array == PlaneArray::Velocity) {
                        values[pixel] = macro.ux;
                        values[chunk_points + pixel] = macro.uy;
                        values[2 * chunk_points + pixel] = macro.uz;
                      } else {
                        resolution[pixel] = level;
                      }
                    }
                  }
                });
          }
        }
      }
      amrex::Gpu::streamSynchronizeAll();
      if (value_components > 0) {
        amrex::Gpu::copy(amrex::Gpu::deviceToHost, device_values.begin(),
                         device_values.begin() +
                             value_components * chunk_points,
                         host_values.begin());
      }
      if (output_array == PlaneArray::RefinementLevel) {
        amrex::Gpu::copy(amrex::Gpu::deviceToHost, device_levels.begin(),
                         device_levels.begin() + chunk_points,
                         host_levels.begin());
      }
      if (output_array == PlaneArray::Density) {
        amrex::Gpu::copy(amrex::Gpu::deviceToHost, device_owners.begin(),
                         device_owners.begin() + chunk_points,
                         host_owners.begin());
      }
      amrex::Gpu::streamSynchronizeAll();
      if (value_components > 0) {
        BL_MPI_REQUIRE(MPI_Reduce(
            rank == 0 ? MPI_IN_PLACE : host_values.data(), host_values.data(),
            static_cast<int>(value_components * chunk_points),
            amrex::ParallelDescriptor::Mpi_typemap<amrex::Real>::type(),
            MPI_SUM, 0, comm));
      }
      if (output_array == PlaneArray::RefinementLevel) {
        BL_MPI_REQUIRE(MPI_Reduce(
            rank == 0 ? MPI_IN_PLACE : host_levels.data(), host_levels.data(),
            static_cast<int>(chunk_points), MPI_INT, MPI_SUM, 0, comm));
      }
      if (output_array == PlaneArray::Density) {
        BL_MPI_REQUIRE(MPI_Reduce(
            rank == 0 ? MPI_IN_PLACE : host_owners.data(), host_owners.data(),
            static_cast<int>(chunk_points), MPI_INT, MPI_SUM, 0, comm));
      }
      if (rank == 0) {
        for (std::size_t pixel = 0; pixel < chunk_points; ++pixel) {
          if (output_array == PlaneArray::Density) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                host_owners[pixel] == 1,
                "Composite sample plane has a missing or duplicate cell.");
            output << host_values[pixel] << '\n';
          } else if (output_array == PlaneArray::Velocity) {
            output << host_values[pixel] << ' '
                   << host_values[chunk_points + pixel] << ' '
                   << host_values[2 * chunk_points + pixel] << '\n';
          } else {
            output << host_levels[pixel] << '\n';
          }
        }
      }
    }
  }
  if (rank == 0) {
    output.close();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        output.good(), "Failed to write composite sample plane output: " +
                           path + "; check free space and permissions.");
  }
  amrex::Print() << "LBM_SAMPLE_PLANE path=" << path << " axis=" << axis
                 << " finest_index=" << cell_index
                 << " physical_position=" << origin[axis]
                 << " points=" << points << '\n';
}

} // namespace lbm3d
