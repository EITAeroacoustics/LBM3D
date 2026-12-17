#include "FwhPlan.H"
#include <LBM3D.H>
#include <PhysicalPopulations.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_Math.H>
#include <algorithm>
#include <AMReX_Print.H>

namespace lbm3d::fwh {
namespace mpi = amrex::ParallelDescriptor;
void DeviceInterval::Start() {
  if (!begin) {
    AMREX_GPU_SAFE_CALL(cudaEventCreate(&begin));
    AMREX_GPU_SAFE_CALL(cudaEventCreate(&end));
  }
  AMREX_GPU_SAFE_CALL(cudaEventRecord(begin, amrex::Gpu::gpuStream()));
}
void DeviceInterval::Stop() {
  AMREX_GPU_SAFE_CALL(cudaEventRecord(end, amrex::Gpu::gpuStream()));
}
void DeviceInterval::Collect() {
  float ms = 0;
  AMREX_GPU_SAFE_CALL(cudaEventElapsedTime(&ms, begin, end));
  seconds += ms * .001;
}
DeviceInterval::~DeviceInterval() {
  if (begin)
    cudaEventDestroy(begin);
  if (end)
    cudaEventDestroy(end);
}
void Sampling::Report() const {
  for (auto const& plan : m_levels)
    if (plan) {
      double times[] = {plan->gather.seconds,
                        plan->wait,
                        plan->independent.seconds + plan->dependent.seconds,
                        plan->build,
                        plan->export_stage,
                        plan->import_stage};
      BL_MPI_REQUIRE(MPI_Reduce(mpi::IOProcessor() ? MPI_IN_PLACE : times,
                                times, 6, MPI_DOUBLE, MPI_MAX,
                                mpi::IOProcessorNumber(), mpi::Communicator()));
      amrex::Print() << "FWH_TIME level=" << plan->groups.front().level
                     << " max_gather_s=" << times[0]
                     << " max_wait_s=" << times[1]
                     << " max_interpolate_s=" << times[2]
                     << " max_build_s=" << times[3]
                     << " max_export_sync_s=" << times[4]
                     << " max_import_enqueue_s=" << times[5] << "\n";
    }
}
bool LevelPlan::Batch::Active(std::vector<Group> const& all, int step) const {
  for (int group : groups)
    if (all[group].clock.Due(step))
      return true;
  return false;
}

void LevelPlan::Sample(LBM3D const& solver, Receiver const& receiver) {
  int const step = solver.Step();
  if (std::none_of(groups.begin(), groups.end(),
                   [&](auto const& g) { return g.clock.Due(step); }))
    return;
  BL_PROFILE("LBM.FwhSample");
  static_assert(sizeof(Macro) == 4 * sizeof(double));
  pending.clear();
  auto post = [&](Batch const& batch, Macro* buffer, bool receiving) {
    // Keep message counts in MPI int range. Both sides traverse subscriptions
    // in the same order, and no request survives a level event.
    for (Index p = 0; p < batch.count;) {
      int const count = std::min<Index>(batch.count - p, 1 << 20);
      auto* data = buffer + batch.start + p;
      auto& request = pending.emplace_back();
      if (receiving)
        BL_MPI_REQUIRE(MPI_Irecv(data, 4 * count, MPI_DOUBLE, batch.peer, tag,
                                 mpi::Communicator(), &request));
      else
        BL_MPI_REQUIRE(MPI_Isend(data, 4 * count, MPI_DOUBLE, batch.peer, tag,
                                 mpi::Communicator(), &request));
      p += count;
    }
  };
  for (auto const& batch : receives)
    if (batch.Active(groups, step))
      post(batch, receive.data(), true);
  // Always reacquire the reader: odd AA steps need physical directions and
  // their current link halos. No macro is reconstructed on a remote ghost.

  auto* macros = values.data();
  auto const* owned = sources.data();
  bool reading = false;
  for (auto const& batch : reads)
    if (batch.Active(groups, step)) {
      auto const& source_solver =
          solvers.empty() ? solver : *solvers.at(batch.peer);
      AMREX_ALWAYS_ASSERT(
          Index(source_solver.Step()) ==
          Index(step) * (Index(1) << (batch.peer - groups.front().level)));
      auto const physical = source_solver.MakePhysicalPopulationReader();
      auto const fields = source_solver.DistributionState().const_arrays();
      if (!reading)
        gather.Start();
      reading = true;
      auto const start = batch.start;
      amrex::ParallelFor(batch.count, [=] AMREX_GPU_DEVICE(Index j) noexcept {
        auto const source = owned[start + j];
        auto const m = physical.ReadMoments(fields[source.local], source.local,
                                            source.i, source.j, source.k);
        macros[start + j] = {m.rho, m.ux, m.uy, m.uz};
      });
    }
  if (reading)
    gather.Stop();
  auto const* indices = exports.data();
  auto* wire = packed.data();
  // Host-side intervals intentionally include the existing stream wait on
  // export. Import is queued on this stream, without an extra fence.
  double export_start = 0;
  bool exporting = false;
  for (auto const& batch : sends)
    if (batch.Active(groups, step)) {
      if (!exporting)
        export_start = amrex::second();
      exporting = true;
      auto const start = batch.start;
      amrex::ParallelFor(batch.count, [=] AMREX_GPU_DEVICE(Index j) noexcept {
        wire[start + j] = macros[indices[start + j]];
      });
      amrex::Gpu::copyAsync(amrex::Gpu::deviceToHost, packed.begin() + start,
                            packed.begin() + start + batch.count,
                            send.begin() + start);
    }
  if (exporting) {
    amrex::Gpu::streamSynchronize();
    export_stage += amrex::second() - export_start;
    for (auto const& batch : sends)
      if (batch.Active(groups, step))
        post(batch, send.data(), false);
  }
  auto const* stencils = rows.data();
  auto const* weights = links.data();
  auto* result = output.data();
  auto* invalid = failed.data();
  bool has_rows = false;
  for (std::size_t i = 0; i < groups.size(); ++i) {
    if (groups[i].clock.Due(step) && (segments[i].local || segments[i].remote))
      has_rows = true;
  }
  auto interpolate = [&](Index first, Index count) {
    if (!count)
      return;
    amrex::ParallelFor(count, [=] AMREX_GPU_DEVICE(Index j) noexcept {
      auto const row = stencils[first + j];
      Macro sample{};
      for (Index k = row.begin; k < row.end; ++k) {
        auto const link = weights[k];
        auto const m = macros[link.slot];
        sample.rho += link.weight * m.rho;
        sample.ux += link.weight * m.ux;
        sample.uy += link.weight * m.uy;
        sample.uz += link.weight * m.uz;
      }
      if (!(sample.rho > 0.) || !amrex::Math::isfinite(sample.rho) ||
          !amrex::Math::isfinite(sample.ux) ||
          !amrex::Math::isfinite(sample.uy) ||
          !amrex::Math::isfinite(sample.uz))
        amrex::Gpu::Atomic::Exch(invalid, 1);
      result[row.output] = sample;
    });
  };
  bool independent_rows = false;
  for (std::size_t i = 0; i < groups.size(); ++i)
    if (groups[i].clock.Due(step) && segments[i].local) {
      if (!independent_rows)
        independent.Start();
      independent_rows = true;
      interpolate(segments[i].start, segments[i].local);
    }
  if (independent_rows)
    independent.Stop();
  auto wait_start = amrex::second();
  for (auto& request : pending)
    BL_MPI_REQUIRE(MPI_Wait(&request, MPI_STATUS_IGNORE));
  if (!pending.empty())
    wait += amrex::second() - wait_start;
  auto const import_start = receives.empty() ? 0. : amrex::second();
  for (auto const& batch : receives)
    if (batch.Active(groups, step))
      amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice,
                            receive.begin() + batch.start,
                            receive.begin() + batch.start + batch.count,
                            values.begin() + sources.size() + batch.start);
  if (!receives.empty())
    import_stage += amrex::second() - import_start;
  auto validate = [&]() {
    if (!has_rows)
      return;
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, failed.begin(), failed.end(),
                     status.begin());
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(status[0] == 0,
                                     "nonphysical FW-H sample at level " +
                                         std::to_string(groups.front().level) +
                                         " step " + std::to_string(step));
  };
  for (std::size_t i = 0; i < groups.size(); ++i) {
    auto const& group = groups[i];
    if (!group.clock.Due(step))
      continue;
    auto const& segment = segments[i];
    Index offset = 0;
    for (Index r = 0; r < group.rounds; ++r) {
      Index const count = std::min<Index>(
          group.row_limit, segment.local + segment.remote - offset);
      if (count > segment.local)
        dependent.Start();
      interpolate(segment.start + offset + segment.local,
                  count - segment.local);
      if (count > segment.local)
        dependent.Stop();
      validate();
      if (count > segment.local)
        dependent.Collect();
      receiver(group, solver, count ? result + segment.output : nullptr, count);
      offset += count;
    }
  }
  if (reading)
    gather.Collect();
  if (independent_rows)
    independent.Collect();
}
} // namespace lbm3d::fwh
