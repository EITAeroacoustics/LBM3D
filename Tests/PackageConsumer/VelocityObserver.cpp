#include "VelocityObserver.H"

#include <LBM3D.H>
#include <PhysicalPopulations.H>

#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <iomanip>

namespace lbm3d::test {

namespace mpi = amrex::ParallelDescriptor;

void VelocityObserver::Initialize(Levels const& levels) {
  AMREX_ALWAYS_ASSERT(m_level >= 0 && std::size_t(m_level) < levels.size());
  auto const& state = levels[m_level]->DistributionState();
  auto const hits = state.boxArray().intersections(amrex::Box(m_cell, m_cell));
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      hits.size() == 1, "Observer cell must belong to one valid box.");
  m_box = hits.front().first;
  m_owner = state.DistributionMap()[m_box];
  Sample(levels);
}

void VelocityObserver::AfterStep(Levels const& levels) { Sample(levels); }

// Keep the CUDA extended lambda outside a private member function.
Moments ReadCell(LBM3D const& solver, int box, amrex::IntVect cell) {
  auto const& state = solver.DistributionState();
  int const local_box = state.localindex(box);
  AMREX_ALWAYS_ASSERT(local_box >= 0);
  auto const field = state[box].const_array();
  // The reader captures the current AA parity. Finish the read before
  // the driver may overwrite this storage on the next step.
  auto const physical = solver.MakePhysicalPopulationReader();
  amrex::Gpu::DeviceScalar<Moments> result;
  auto* value = result.dataPtr();
  amrex::ParallelFor(1, [=] AMREX_GPU_DEVICE(int) noexcept {
    *value = physical.ReadMoments(field, local_box, cell[0], cell[1], cell[2]);
  });
  amrex::Gpu::streamSynchronize();
  return result.dataValue();
}

void VelocityObserver::Sample(Levels const& levels) {
  auto const& solver = *levels[m_level];
  if (mpi::MyProc() == m_owner) {
    auto const moments = ReadCell(solver, m_box, m_cell);
    m_velocity = {moments.ux, moments.uy, moments.uz};
  }

  int const root = mpi::IOProcessorNumber();
  if (m_owner != root) {
    // Advance the tag sequence on every rank, including empty ranks.
    int const tag = mpi::SeqNum();
    if (mpi::MyProc() == m_owner)
      mpi::Send(m_velocity.data(), m_velocity.size(), root, tag);
    else if (mpi::IOProcessor())
      mpi::Recv(m_velocity.data(), m_velocity.size(), m_owner, tag);
  }
  if (mpi::IOProcessor())
    amrex::Print() << std::setprecision(17)
                   << "OBSERVER_VELOCITY step=" << levels.front()->Step()
                   << " level=" << m_level << " level_step=" << solver.Step()
                   << " ux=" << m_velocity[0] << " uy=" << m_velocity[1]
                   << " uz=" << m_velocity[2] << '\n';
}

void VelocityObserver::BeforeCheckpoint(Levels const& levels) {
  amrex::Print() << "OBSERVER_CHECKPOINT step=" << levels.front()->Step()
                 << '\n';
}

void VelocityObserver::Finish(Levels const& levels) {
  amrex::Print() << "OBSERVER_FINISH step=" << levels.front()->Step() << '\n';
}

} // namespace lbm3d::test
