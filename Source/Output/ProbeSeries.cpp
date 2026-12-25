#include <SampleStorage.H>
#include <AMReX_BLProfiler.H>
#include "ProbeSeries.H"
#include "PointGather.H"
#include "StagedTextFile.H"

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

namespace lbm3d {
namespace {
constexpr int maximum_probe_buffer_steps = 64;
} // namespace

std::shared_ptr<ProbeSeries::Plan const>
ProbeSeries::Bind(std::vector<LBM3D const*> levels, DistributedPoints points,
                  SampleStorage& bytes) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!levels.empty(),
                                   "Probe series requires a solver level.");
  auto plan = std::make_shared<Plan>();
  plan->levels = std::move(levels);
  plan->all_points = std::move(points.all);
  plan->point_count = static_cast<int>(plan->all_points->size());
  // All ranks, including empty owners, must drain the same slot count.
  int shape[]{plan->point_count,
              std::accumulate(points.owner_counts.begin(),
                              points.owner_counts.end(), 0),
              !points.stencils.empty()};
  amrex::ParallelDescriptor::Bcast(
      shape, 3, amrex::ParallelDescriptor::IOProcessorNumber());
  plan->point_count = shape[0];
  plan->unique_points = shape[1];
  plan->linear = shape[2] != 0;
  plan->gather.Bind(plan->levels, points);
  plan->gather.AddStorage(bytes);
  bytes.host += CapacityBytes(plan->levels);
  return plan;
}

struct ProbeSeries::Impl {
  struct SampleEvent {
    int coarse_step;
    double time;
  };

  Impl(std::shared_ptr<Plan const> layout, PointBuffers& work,
       std::string const& output_path, int sample_interval_steps,
       std::vector<std::string> const& fields, bool protect_files)
      : plan(std::move(layout)), buffers(work),
        interval_steps(sample_interval_steps), exclusive(protect_files),
        final_output_path(output_path) {
    int const rank = amrex::ParallelDescriptor::MyProc();
    int const root = amrex::ParallelDescriptor::IOProcessorNumber();
    field_count = static_cast<int>(fields.size());
    for (int component = 0; component < field_count; ++component) {
      field_indices[component] = fields[component] == "rho"  ? 0
                                 : fields[component] == "ux" ? 1
                                 : fields[component] == "uy" ? 2
                                                             : 3;
    }
    // Cell mode retains the original CSV cadence. Linear mode budgets
    // against distinct support cells, retaining at least one frame.
    auto const frame_bytes =
        field_count * sizeof(amrex::Real) *
        (plan->linear ? plan->unique_points : plan->point_count);
    buffer_steps =
        std::clamp(static_cast<int>(PointBuffers::target_bytes / frame_bytes),
                   1, maximum_probe_buffer_steps);

    sample_events.reserve(buffer_steps);
    device_values.resize(field_count * plan->gather.LocalCount() *
                         buffer_steps);
    if (amrex::ParallelDescriptor::NProcs() > 1)
      buffers.local.reserve(device_values.size(), amrex::GrowthStrategy::Exact);
    if (rank == root) {
      buffers.received.reserve(field_count * plan->unique_points * buffer_steps,
                               amrex::GrowthStrategy::Exact);
      auto const partial = ProbeSeries::PartialOutputPath(final_output_path);
      if (exclusive) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(staged.Create(partial),
                                         "Cannot reserve new probe output: " +
                                             partial);
      } else {
        native_output.open(partial);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(native_output.good(),
                                         "Cannot open probe series output: " +
                                             partial);
      }
      output << "coarse_step,time,point,x,y,z,level,level_step,i,j,k";
      for (auto const& field : fields) {
        output << ',' << field;
      }
      output << '\n' << std::setprecision(17);
    }
  }

  sample_point_detail::PointTarget Target() {
    auto const slot = sample_events.size() - 1;
    return {device_values.data() +
                slot * plan->gather.LocalCount() * field_count,
            field_count, field_indices};
  }

  void Flush() {
    int const slots = static_cast<int>(sample_events.size());
    if (slots == 0) {
      return;
    }
    plan->gather.Collect(drain, buffers, device_values, slots, field_count);
    if (amrex::ParallelDescriptor::IOProcessor()) {
      for (int slot = 0; slot < slots; ++slot) {
        for (int point = 0; point < plan->point_count; ++point) {
          auto const& location = (*plan->all_points)[point];
          std::int64_t const level_step =
              std::int64_t{sample_events[slot].coarse_step} << location.level;
          output << sample_events[slot].coarse_step << ','
                 << sample_events[slot].time << ',' << point;
          for (amrex::Real coordinate : location.requested) {
            output << ',' << coordinate;
          }
          output << ',' << location.level << ',' << level_step;
          for (int cell : location.cell) {
            output << ',' << cell;
          }
          for (auto value : plan->gather.Values(drain, buffers, point, slot))
            output << ',' << value;
          output << '\n';
        }
      }
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(output.good(),
                                       "Failed to write probe series output.");
    }
    last_written_step = sample_events.back().coarse_step;
    sample_events.clear();
  }

  std::streamoff CheckpointOffset() {
    if (exclusive)
      return staged.FlushAndCheck();
    native_output.flush();
    return native_output.tellp();
  }

  void Finish() {
    Flush();
    if (amrex::ParallelDescriptor::IOProcessor()) {
      if (exclusive) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            staged.Finish(final_output_path),
            "Cannot publish probe series output " + final_output_path +
                ". Check the partial file, free space and destination.");
        return;
      }
      native_output.close();
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(native_output.good(),
                                       "Failed to close probe series output.");
      std::error_code error;
      auto const partial = ProbeSeries::PartialOutputPath(final_output_path);
      std::filesystem::rename(partial, final_output_path, error);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          !error, "Cannot publish probe series output " + final_output_path +
                      ": " + error.message());
    }
  }

  std::shared_ptr<Plan const> plan;
  PointBuffers& buffers;
  sample_point_detail::PointGather::Drain drain;
  amrex::Gpu::DeviceVector<amrex::Real> device_values;
  amrex::GpuArray<int, 4> field_indices{};
  int interval_steps = 1;
  int field_count = 0;
  bool exclusive;
  std::vector<SampleEvent> sample_events;
  StagedTextFile staged;
  std::ofstream native_output;
  std::ostream& output = exclusive ? staged.Stream() : native_output;
  std::string final_output_path;
  int buffer_steps = 1;
  int last_written_step = 0;
};

std::string ProbeSeries::PartialOutputPath(std::string const& output_path) {
  return output_path + ".partial";
}

ProbeSeries::ProbeSeries(std::shared_ptr<Plan const> plan,
                         PointBuffers& buffers, std::string const& output_path,
                         int interval_steps,
                         std::vector<std::string> const& fields,
                         bool protect_files)
    : m_impl(std::make_unique<Impl>(std::move(plan), buffers, output_path,
                                    interval_steps, fields, protect_files)) {}

ProbeSeries::~ProbeSeries() = default;

void ProbeSeries::AddStorage(SampleStorage& bytes) const {
  auto const& p = *m_impl;
  bytes.device += CapacityBytes(p.device_values);
  bytes.host += CapacityBytes(p.drain.counts, p.drain.offsets, p.sample_events);
}

void ProbeSeries::RecordCoarseStep(
    std::vector<std::unique_ptr<ProbeSeries>> const& groups, int coarse_step,
    amrex::Real coarse_dt) {
  if (groups.empty())
    return;
  BL_PROFILE("LBM.ProbeSeries::RecordCoarseStep");
  bool launched = false, full = false;
  Impl* pending = nullptr;
  for (auto const& group : groups) {
    auto& p = *group->m_impl;
    if (coarse_step % p.interval_steps)
      continue;
    p.sample_events.push_back({coarse_step, coarse_step * coarse_dt});
    full |= p.sample_events.size() == p.buffer_steps;
    if (!p.plan->gather.LocalCount())
      continue;
    // Wait for all AA producers once. All batches then read on this stream.
    if (!launched)
      amrex::Gpu::streamSynchronizeAll();
    launched = true;
    // Pair consecutive due groups only. Keep independent slots and flush
    // order, with no per-step map or intermediate device field.
    if (pending && pending->plan == p.plan) {
      p.plan->gather.Launch(p.plan->levels, pending->Target(), p.Target());
      pending = nullptr;
    } else {
      if (pending)
        pending->plan->gather.Launch(pending->plan->levels, pending->Target());
      pending = &p;
    }
  }
  if (pending)
    pending->plan->gather.Launch(pending->plan->levels, pending->Target());
  // Complete reads before the next in-place step. Empty owners still enter
  // the same gather sequence when a group's bounded buffer fills.
  if (launched)
    amrex::Gpu::streamSynchronize();
  if (!full)
    return;
  for (auto const& group : groups) {
    auto& p = *group->m_impl;
    if (p.sample_events.size() == p.buffer_steps)
      p.Flush();
  }
}

void ProbeSeries::FlushCheckpoint(std::ostream& index,
                                  std::string const& group) {
  m_impl->Flush();
  if (!amrex::ParallelDescriptor::IOProcessor())
    return;
  auto const end = m_impl->CheckpointOffset();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_impl->output.good() && end >= 0,
      "Cannot flush probe data before checkpoint: " +
          m_impl->final_output_path);
  index << group << ' ' << m_impl->interval_steps << ' '
        << m_impl->last_written_step << ' ' << end << ' '
        << std::quoted(
               std::filesystem::absolute(m_impl->final_output_path).string())
        << '\n';
}

void ProbeSeries::Finish() { m_impl->Finish(); }

} // namespace lbm3d
