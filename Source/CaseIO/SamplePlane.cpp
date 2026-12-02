#include "SamplePlane.H"

#include <LBM3D.H>

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_GpuLaunch.H>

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

} // namespace lbm3d
