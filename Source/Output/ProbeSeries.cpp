#include <SampleStorage.H>
#include <FixedLevelClock.H>
#include <AMReX_BLProfiler.H>
#include "ProbeSeries.H"
#include "PointGather.H"
#include "StagedTextFile.H"

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace lbm3d {

std::shared_ptr<ProbeSeries::Plan const>
ProbeSeries::Bind(std::vector<LBM3D const*> levels, DistributedPoints points,
                  SampleStorage& bytes) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!levels.empty(),
                                   "Probe series requires a solver level.");
  auto plan = std::make_shared<Plan>();
  plan->levels = std::move(levels);
  plan->all_points = std::move(points.all);
  plan->point_count = points.probe_shape[0];
  plan->unique_points = points.probe_shape[1];
  plan->linear = points.probe_linear;
  plan->gather.Bind(plan->levels, points);
  plan->gather.AddStorage(bytes);
  bytes.host += CapacityBytes(plan->levels);
  return plan;
}

ProbeBatch::ProbeBatch(std::size_t input_index, int interval, int points,
                       std::vector<std::string> const& fields)
    : input(input_index), interval_steps(interval) {
  AMREX_ALWAYS_ASSERT(!fields.empty() && fields.size() <= 4);
  field_count = column_count = static_cast<int>(fields.size());
  for (int component = 0; component < field_count; ++component) {
    field_indices[component] = fields[component] == "rho"  ? 0
                               : fields[component] == "ux" ? 1
                               : fields[component] == "uy" ? 2
                                                           : 3;
  }
  // Cell mode retains the original CSV cadence. Linear mode budgets
  // against distinct support cells, retaining at least one frame.
  buffer_steps = PointBuffers::Steps(points, field_count);
  reserved_steps = buffer_steps;
}

// Keep the first output's field order and append missing components.
// Share only if the batch still fits the largest original frame.
bool ProbeBatch::Include(ProbeBatch& other) {
  if (input != other.input || interval_steps != other.interval_steps ||
      buffer_steps != other.buffer_steps)
    return false;
  auto fields = field_indices;
  int width = field_count;
  std::array<int, 4> mapping{};
  for (int i = 0; i < other.column_count; ++i) {
    int j = 0;
    while (j < width && fields[j] != other.field_indices[i])
      ++j;
    if (j == width) {
      if (width == std::max(field_count, other.column_count))
        return false;
      fields[width++] = other.field_indices[i];
    }
    mapping[i] = j;
  }
  field_indices = fields;
  field_count = width;
  other.columns = mapping;
  ++output_count;
  return true;
}

struct ProbeSeries::Impl : ProbeBatch {
  Impl(std::shared_ptr<Plan const> layout, PointBuffers& work,
       std::string const& output_path, ProbeBatch const& batch,
       std::vector<std::string> const& fields, bool protect_files)
      : ProbeBatch(batch), plan(std::move(layout)), buffers(work),
        exclusive(protect_files), final_output_path(output_path) {
    if (amrex::ParallelDescriptor::IOProcessor()) {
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

  void Allocate() {
    sample_events.reserve(reserved_steps);
    device_values.resize(Elements(plan->gather.LocalCount()),
                         amrex::GrowthStrategy::Exact);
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
    auto const* path = &final_output_path;
    if (amrex::ParallelDescriptor::IOProcessor()) {
      for (int slot = 0; slot < slots && drain.failure.empty(); ++slot) {
        for (int point = 0; point < plan->point_count; ++point) {
          auto const& location = (*plan->all_points)[point];
          std::int64_t const level_step = detail::LevelStep(
              sample_events[slot].coarse_step, location.level);
          auto const values =
              plan->gather.Values(drain, buffers, point, slot, field_indices,
                                  sample_events[slot].coarse_step);
          if (values.empty()) {
            // A merged field need not belong to the first output.
            for (auto const& group : outputs) {
              auto const& sink = *group->m_impl;
              auto const columns =
                  std::span(sink.columns).first(sink.column_count);
              if (std::find(columns.begin(), columns.end(),
                            drain.invalid_column) != columns.end()) {
                path = &sink.final_output_path;
                break;
              }
            }
            break;
          }
          for (auto const& group : outputs) {
            auto& sink = *group->m_impl;
            auto& out = sink.output;
            out << sample_events[slot].coarse_step << ','
                << sample_events[slot].time << ',' << point;
            for (amrex::Real coordinate : location.requested)
              out << ',' << coordinate;
            out << ',' << location.level << ',' << level_step;
            for (int cell : location.cell)
              out << ',' << cell;
            for (int i = 0; i < sink.column_count; ++i)
              out << ',' << values[sink.columns[i]];
            out << '\n';
          }
        }
      }
      for (auto const& group : outputs)
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            group->m_impl->output.good(),
            "Failed to write probe series output.");
    }
    drain.Check(*path);
    for (auto const& group : outputs)
      group->m_impl->last_written_step = sample_events.back().coarse_step;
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
  // Only the first member of each batch owns slots and drains them.
  std::span<std::unique_ptr<ProbeSeries> const> outputs;
  bool exclusive;
  std::vector<SampleEvent> sample_events;
  StagedTextFile staged;
  std::ofstream native_output;
  std::ostream& output = exclusive ? staged.Stream() : native_output;
  std::string final_output_path;
  int last_written_step = 0;
};

std::string ProbeSeries::PartialOutputPath(std::string const& output_path) {
  return output_path + ".partial";
}

ProbeSeries::ProbeSeries(std::shared_ptr<Plan const> plan,
                         PointBuffers& buffers, std::string const& output_path,
                         ProbeBatch const& batch,
                         std::vector<std::string> const& fields,
                         bool protect_files)
    : m_impl(std::make_unique<Impl>(std::move(plan), buffers, output_path,
                                    batch, fields, protect_files)) {}

ProbeSeries::~ProbeSeries() = default;

void ProbeSeries::PrepareBatches(
    std::vector<std::unique_ptr<ProbeSeries>> const& groups) {
  if (groups.empty())
    return;
  // All batches of one observer drain serially. Allocate each shared
  // buffer once at its own high-water mark, as in PlannedStorage().
  auto& buffers = groups.front()->m_impl->buffers;
  std::size_t local = 0, received = 0;
  std::span pending(groups);
  while (!pending.empty()) {
    auto& batch = *pending.front()->m_impl;
    AMREX_ALWAYS_ASSERT(&batch.buffers == &buffers);
    auto const count = batch.output_count;
    batch.outputs = pending.first(count);
    batch.Allocate();
    local = std::max(local, batch.device_values.size());
    received = std::max(received, batch.Elements(batch.plan->unique_points));
    pending = pending.subspan(count);
  }
  if (amrex::ParallelDescriptor::NProcs() > 1)
    buffers.local.reserve(local, amrex::GrowthStrategy::Exact);
  if (amrex::ParallelDescriptor::IOProcessor())
    buffers.received.reserve(received, amrex::GrowthStrategy::Exact);
}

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
    if (p.outputs.empty() || coarse_step % p.interval_steps)
      continue;
    AMREX_ALWAYS_ASSERT(p.sample_events.size() < p.reserved_steps);
    p.sample_events.push_back({coarse_step, coarse_step * coarse_dt});
    full |= p.sample_events.size() == p.buffer_steps;
    if (!p.plan->gather.LocalCount())
      continue;
    // Wait for all AA producers once. All batches then read on this stream.
    if (!launched)
      amrex::Gpu::streamSynchronizeAll();
    launched = true;
    // Pair consecutive due batches only. Keep independent slots and flush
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
