#include "SamplePlane.H"
#include "CoverageMask.H"

#include <LBM3D.H>

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Print.H>

#include <mpi.h>

#include <array>
#include <fstream>
#include <iomanip>
#include <limits>
#include <vector>

namespace lbm3d {

void WriteSamplePlane(LBM3D const& solver, int axis, int cell_index,
                      std::string const& path) {
  auto const& domain = solver.DomainGeometry().Domain();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      axis >= 0 && axis < 3 && cell_index >= domain.smallEnd(axis) &&
          cell_index <= domain.bigEnd(axis),
      "Sample plane axis or cell index lies outside the domain.");
  int const d0 = axis == 0 ? 1 : 0;
  int const d1 = axis == 2 ? 1 : 2;
  int const n0 = domain.length(d0);
  int const n1 = domain.length(d1);
  std::size_t const points = static_cast<std::size_t>(n0) * n1;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(4 * points <=
                                       std::numeric_limits<int>::max(),
                                   "Sample plane exceeds the MPI count limit.");
  std::vector<amrex::Real> host(4 * points, 0.0);
  amrex::Gpu::DeviceVector<amrex::Real> device(host.size());
  amrex::Gpu::copy(amrex::Gpu::hostToDevice, host.begin(), host.end(),
                   device.begin());
  auto* values = device.data();
  auto const& distribution = solver.DistributionState();
  auto const physical = solver.MakePhysicalPopulationReader();
  auto const lo = domain.smallEnd();
  for (amrex::MFIter mfi(distribution, false); mfi.isValid(); ++mfi) {
    amrex::Box slice = mfi.validbox();
    if (cell_index < slice.smallEnd(axis) || cell_index > slice.bigEnd(axis)) {
      continue;
    }
    slice.setSmall(axis, cell_index);
    slice.setBig(axis, cell_index);
    auto const f = distribution[mfi].const_array();
    amrex::ParallelFor(slice,
                       [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                         int const coord[3] = {i, j, k};
                         std::size_t const index =
                             (coord[d0] - lo[d0]) + n0 * (coord[d1] - lo[d1]);
                         auto const macro = physical.ReadMoments(f, i, j, k);
                         values[index] = macro.rho;
                         values[points + index] = macro.ux;
                         values[2 * points + index] = macro.uy;
                         values[3 * points + index] = macro.uz;
                       });
  }
  amrex::Gpu::copy(amrex::Gpu::deviceToHost, device.begin(), device.end(),
                   host.begin());
  amrex::Gpu::streamSynchronizeAll();
  MPI_Comm const comm = amrex::ParallelContext::CommunicatorSub();
  BL_MPI_REQUIRE(
      MPI_Allreduce(MPI_IN_PLACE, host.data(), static_cast<int>(host.size()),
                    amrex::ParallelDescriptor::Mpi_typemap<amrex::Real>::type(),
                    MPI_SUM, comm));
  int rank = -1;
  MPI_Comm_rank(comm, &rank);
  if (rank != 0) {
    return;
  }
  std::ofstream output(path);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(output.is_open(),
                                   "Cannot write the requested sample plane.");
  output << "i,j,k,rho,ux,uy,uz\n" << std::setprecision(17);
  for (int b = 0; b < n1; ++b) {
    for (int a = 0; a < n0; ++a) {
      int coord[3] = {lo[0], lo[1], lo[2]};
      coord[axis] = cell_index;
      coord[d0] += a;
      coord[d1] += b;
      std::size_t const index = a + static_cast<std::size_t>(n0) * b;
      output << coord[0] << ',' << coord[1] << ',' << coord[2] << ','
             << host[index] << ',' << host[points + index] << ','
             << host[2 * points + index] << ',' << host[3 * points + index]
             << '\n';
    }
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(output.good(),
                                   "Failed to write the sample plane.");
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
  int const d0 = axis == 0 ? 1 : 0;
  int const d1 = axis == 2 ? 1 : 2;
  int const n0 = fine_domain.length(d0);
  int const n1 = fine_domain.length(d1);
  std::size_t const points = static_cast<std::size_t>(n0) * n1;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      4 * points <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
      "Composite sample plane exceeds the MPI count limit.");

  std::vector<amrex::Real> host_values(4 * points, 0.0);
  std::vector<int> host_levels(points, 0);
  std::vector<int> host_owners(points, 0);
  amrex::Gpu::DeviceVector<amrex::Real> device_values(host_values.size());
  amrex::Gpu::DeviceVector<int> device_levels(points);
  amrex::Gpu::DeviceVector<int> device_owners(points);
  amrex::Gpu::copy(amrex::Gpu::hostToDevice, host_values.begin(),
                   host_values.end(), device_values.begin());
  amrex::Gpu::copy(amrex::Gpu::hostToDevice, host_levels.begin(),
                   host_levels.end(), device_levels.begin());
  amrex::Gpu::copy(amrex::Gpu::hostToDevice, host_owners.begin(),
                   host_owners.end(), device_owners.begin());
  amrex::Gpu::streamSynchronizeAll();
  auto* values = device_values.data();
  auto* resolution = device_levels.data();
  auto* owners = device_owners.data();

  int const finest_level = static_cast<int>(levels.size()) - 1;
  for (int level = 0; level < levels.size(); ++level) {
    auto const& solver = *levels[level];
    auto const& domain = solver.DomainGeometry().Domain();
    auto const& distribution = solver.DistributionState();
    int const ratio = 1 << (finest_level - level);
    int const plane_index = domain.smallEnd(axis) +
                            (cell_index - fine_domain.smallEnd(axis)) / ratio;
    auto const physical = solver.MakePhysicalPopulationReader();
    amrex::iMultiFab mask(distribution.boxArray(),
                          distribution.DistributionMap(), 1, 0);
    FillCoveredCellMask(mask, level < covered_regions.size()
                                  ? &covered_regions[level]
                                  : nullptr);
    amrex::IntVect const domain_lo = domain.smallEnd();
    for (amrex::MFIter mfi(distribution, false); mfi.isValid(); ++mfi) {
      amrex::Box slice = mfi.validbox();
      if (plane_index < slice.smallEnd(axis) ||
          plane_index > slice.bigEnd(axis)) {
        continue;
      }
      slice.setSmall(axis, plane_index);
      slice.setBig(axis, plane_index);
      auto const field = distribution[mfi].const_array();
      auto const covered_cells = mask.const_array(mfi);
      amrex::ParallelFor(
          slice, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            int const cell[3] = {i, j, k};
            if (covered_cells(i, j, k) != 0) {
              return;
            }
            auto const macro = physical.ReadMoments(field, i, j, k);
            int const first0 = (cell[d0] - domain_lo[d0]) * ratio;
            int const first1 = (cell[d1] - domain_lo[d1]) * ratio;
            for (int b = 0; b < ratio; ++b) {
              for (int a = 0; a < ratio; ++a) {
                std::size_t const pixel =
                    first0 + a + static_cast<std::size_t>(n0) * (first1 + b);
                values[pixel] = macro.rho;
                values[points + pixel] = macro.ux;
                values[2 * points + pixel] = macro.uy;
                values[3 * points + pixel] = macro.uz;
                resolution[pixel] = level;
                owners[pixel] = 1;
              }
            }
          });
    }
    // The mask belongs to this level; finish kernels that read it first.
    amrex::Gpu::streamSynchronizeAll();
  }
  amrex::Gpu::streamSynchronizeAll();
  amrex::Gpu::copy(amrex::Gpu::deviceToHost, device_values.begin(),
                   device_values.end(), host_values.begin());
  amrex::Gpu::copy(amrex::Gpu::deviceToHost, device_levels.begin(),
                   device_levels.end(), host_levels.begin());
  amrex::Gpu::copy(amrex::Gpu::deviceToHost, device_owners.begin(),
                   device_owners.end(), host_owners.begin());
  amrex::Gpu::streamSynchronizeAll();

  MPI_Comm const comm = amrex::ParallelContext::CommunicatorSub();
  BL_MPI_REQUIRE(MPI_Allreduce(
      MPI_IN_PLACE, host_values.data(), static_cast<int>(host_values.size()),
      amrex::ParallelDescriptor::Mpi_typemap<amrex::Real>::type(), MPI_SUM,
      comm));
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, host_levels.data(),
                               static_cast<int>(points), MPI_INT, MPI_SUM,
                               comm));
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, host_owners.data(),
                               static_cast<int>(points), MPI_INT, MPI_SUM,
                               comm));
  for (int count : host_owners) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        count == 1, "Composite sample plane has a missing or duplicate cell.");
  }
  int rank = -1;
  MPI_Comm_rank(comm, &rank);
  if (rank != 0) {
    return;
  }

  std::array<int, 3> dimensions{fine_domain.length(0), fine_domain.length(1),
                                fine_domain.length(2)};
  dimensions[axis] = 1;
  std::array<amrex::Real, 3> origin{};
  for (int d = 0; d < 3; ++d) {
    origin[d] = fine_geometry.ProbLo(d) +
                (d == axis ? cell_index - fine_domain.smallEnd(d) + 0.5 : 0.5) *
                    fine_geometry.CellSize(d);
  }
  std::ofstream output(path);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(output.good(),
                                   "Cannot write the composite sample plane.");
  output << "# vtk DataFile Version 3.0\n"
         << "LBM3D composite macroscopic plane\n"
         << "ASCII\nDATASET STRUCTURED_POINTS\n"
         << std::setprecision(17) << "DIMENSIONS " << dimensions[0] << ' '
         << dimensions[1] << ' ' << dimensions[2] << "\nORIGIN " << origin[0]
         << ' ' << origin[1] << ' ' << origin[2] << "\nSPACING "
         << fine_geometry.CellSize(0) << ' ' << fine_geometry.CellSize(1) << ' '
         << fine_geometry.CellSize(2) << "\nPOINT_DATA " << points
         << "\nSCALARS rho double 1\nLOOKUP_TABLE default\n";
  for (std::size_t pixel = 0; pixel < points; ++pixel) {
    output << host_values[pixel] << '\n';
  }
  output << "VECTORS velocity double\n";
  for (std::size_t pixel = 0; pixel < points; ++pixel) {
    output << host_values[points + pixel] << ' '
           << host_values[2 * points + pixel] << ' '
           << host_values[3 * points + pixel] << '\n';
  }
  output << "SCALARS refinement_level int 1\nLOOKUP_TABLE default\n";
  for (int level : host_levels) {
    output << level << '\n';
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      output.good(), "Failed to write the composite sample plane.");
  amrex::Print() << "LBM_SAMPLE_PLANE path=" << path << " axis=" << axis
                 << " finest_index=" << cell_index
                 << " physical_position=" << origin[axis]
                 << " points=" << points << '\n';
}

void WriteSamplePlane(std::vector<LBM3D const*> const& levels,
                      std::vector<amrex::Box> const& covered_regions, int axis,
                      int cell_index, std::string const& path) {
  std::vector<amrex::BoxArray> footprints;
  footprints.reserve(covered_regions.size());
  for (auto const& region : covered_regions) {
    footprints.emplace_back(region);
  }
  WriteSamplePlane(levels, footprints, axis, cell_index, path);
}

} // namespace lbm3d
