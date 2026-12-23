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
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <utility>
#include <vector>

namespace lbm3d {
namespace {
constexpr int maximum_probe_buffer_steps = 64;
} // namespace

using namespace sample_point_detail;

struct ProbeSeries::Impl {
  struct SampleEvent {
    int coarse_step;
    double time;
  };

  Impl(std::vector<LBM3D const*> solvers, DistributedPoints distributed,
       PointBuffers& work, std::string const& output_path,
       int sample_interval_steps, std::vector<std::string> const& fields,
       bool protect_files)
      : levels(std::move(solvers)), buffers(work),
        interval_steps(sample_interval_steps), exclusive(protect_files),
        final_output_path(output_path) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!levels.empty(),
                                     "Probe series requires a solver level.");
    int const rank = amrex::ParallelDescriptor::MyProc();
    int const root = amrex::ParallelDescriptor::IOProcessorNumber();
    field_count = static_cast<int>(fields.size());
    for (int component = 0; component < field_count; ++component) {
      field_indices[component] = fields[component] == "rho"  ? 0
                                 : fields[component] == "ux" ? 1
                                 : fields[component] == "uy" ? 2
                                                             : 3;
    }
    int point_count = static_cast<int>(distributed.all.size());
    amrex::ParallelDescriptor::Bcast(&point_count, 1, root);
    buffer_steps = std::max(
        1, std::min(maximum_probe_buffer_steps,
                    static_cast<int>(
                        PointBuffers::target_bytes /
                        (field_count * sizeof(amrex::Real) * point_count))));

    std::vector<DeviceCell> local_cells;
    batches = gather.Bind(levels, distributed, local_cells);
    all_points = std::move(distributed.all);
    sample_events.reserve(buffer_steps);
    local_point_count = static_cast<int>(local_cells.size());
    device_cells.resize(local_cells.size());
    device_values.resize(field_count * local_cells.size() * buffer_steps);
    if (amrex::ParallelDescriptor::NProcs() > 1)
      buffers.local.reserve(device_values.size(), amrex::GrowthStrategy::Exact);
    if (rank == root)
      buffers.received.reserve(field_count * point_count * buffer_steps,
                               amrex::GrowthStrategy::Exact);
    if (!local_cells.empty()) {
      amrex::Gpu::copy(amrex::Gpu::hostToDevice, local_cells.begin(),
                       local_cells.end(), device_cells.begin());
    }
    if (rank == root) {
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

  void Flush() {
    int const slots = static_cast<int>(sample_events.size());
    if (slots == 0) {
      return;
    }
    gather.Collect(buffers, device_values, slots, field_count);
    if (amrex::ParallelDescriptor::IOProcessor()) {
      for (int slot = 0; slot < slots; ++slot) {
        for (int point = 0; point < all_points.size(); ++point) {
          auto const& location = all_points[point];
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
          for (auto value : gather.Values(buffers, point, slot))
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

  std::vector<LBM3D const*> levels;
  std::vector<PointLocation> all_points;
  PointBuffers& buffers;
  PointGather gather;
  std::vector<std::vector<BoxBatch>> batches;
  amrex::Gpu::DeviceVector<DeviceCell> device_cells;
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
  int local_point_count = 0;
};

std::string ProbeSeries::PartialOutputPath(std::string const& output_path) {
  return output_path + ".partial";
}

ProbeSeries::ProbeSeries(std::vector<LBM3D const*> levels,
                         DistributedPoints distributed, PointBuffers& buffers,
                         std::string const& output_path, int interval_steps,
                         std::vector<std::string> const& fields,
                         bool protect_files)
    : m_impl(std::make_unique<Impl>(std::move(levels), std::move(distributed),
                                    buffers, output_path, interval_steps,
                                    fields, protect_files)) {}

ProbeSeries::~ProbeSeries() = default;

void ProbeSeries::AddStorage(SampleStorage& bytes) const {
  auto const& p = *m_impl;
  bytes.device += CapacityBytes(p.device_cells, p.device_values);
  p.gather.AddStorage(bytes);
  bytes.host +=
      CapacityBytes(p.levels, p.all_points, p.sample_events, p.batches);
  for (auto const& level : p.batches)
    bytes.host += CapacityBytes(level);
}

void ProbeSeries::RecordCoarseStep(
    std::vector<std::unique_ptr<ProbeSeries>> const& groups, int coarse_step,
    amrex::Real coarse_dt) {
  if (groups.empty())
    return;
  BL_PROFILE("LBM.ProbeSeries::RecordCoarseStep");
  bool launched = false;
  for (auto const& group : groups) {
    auto& p = *group->m_impl;
    if (coarse_step % p.interval_steps)
      continue;
    int const slot = static_cast<int>(p.sample_events.size());
    p.sample_events.push_back({coarse_step, coarse_step * coarse_dt});
    if (!p.local_point_count)
      continue;
    // Wait for all AA producers once. All batches then read on this stream.
    if (!launched)
      amrex::Gpu::streamSynchronizeAll();
    launched = true;
    for (int level = 0; level < p.levels.size(); ++level)
      LaunchPointSampling(*p.levels[level], p.batches[level],
                          p.device_cells.data(), p.device_values.data(), slot,
                          p.local_point_count, p.field_count, p.field_indices);
  }
  // Complete reads before the next in-place step. Empty owners still enter
  // the same gather sequence when a group's bounded buffer fills.
  if (launched)
    amrex::Gpu::streamSynchronize();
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
