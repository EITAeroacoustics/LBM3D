#include <AMReX_BLProfiler.H>
#include "ProbeSeries.H"
#include "SamplePointPlan.H"

#include <LBM3D.H>

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <utility>
#include <vector>

namespace lbm3d {
namespace {
constexpr int maximum_probe_buffer_steps = 64;
constexpr std::size_t probe_buffer_target_bytes = 8 << 20;
} // namespace

using namespace sample_point_detail;

struct ProbeSeries::Impl {
  struct SampleEvent {
    int coarse_step;
    double time;
  };

  Impl(std::vector<LBM3D const*> solvers, std::string const& input_path,
       std::string const& output_path, int sample_interval_steps,
       std::vector<std::string> selected_fields, bool use_legacy_header,
       bool protect_files)
      : levels(std::move(solvers)), fields(std::move(selected_fields)),
        interval_steps(sample_interval_steps), legacy_header(use_legacy_header),
        exclusive(protect_files), final_output_path(output_path) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!levels.empty(),
                                     "Probe series requires a solver level.");
    int const rank = amrex::ParallelDescriptor::MyProc();
    int const root = amrex::ParallelDescriptor::IOProcessorNumber();
    MPI_Comm const communicator = amrex::ParallelDescriptor::Communicator();
    field_count = static_cast<int>(fields.size());
    for (int component = 0; component < field_count; ++component) {
      field_indices[component] = fields[component] == "rho"  ? 0
                                 : fields[component] == "ux" ? 1
                                 : fields[component] == "uy" ? 2
                                                             : 3;
    }
    std::vector<PointLocation> requested;
    if (rank == root) {
      PointCsvReader reader(input_path, legacy_header
                                            ? "lbm3d.probe_series_input"
                                            : "lbm3d.probe group input");
      PointLocation point;
      while (reader.Next(point)) {
        requested.push_back(point);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            requested.size() <= sample_points_per_batch,
            "Probe series supports at most 65536 fixed points.");
      }
    }
    point_count = static_cast<int>(requested.size());
    BL_MPI_REQUIRE(MPI_Bcast(&point_count, 1, MPI_INT, root, communicator));
    auto distributed = DistributePoints(std::move(requested), levels);
    all_points = std::move(distributed.all);
    auto const& owned = distributed.local;
    buffer_steps = std::max(
        1, std::min(maximum_probe_buffer_steps,
                    static_cast<int>(
                        probe_buffer_target_bytes /
                        (field_count * sizeof(amrex::Real) * point_count))));

    batches.resize(levels.size());
    std::vector<DeviceCell> local_cells;
    for (int level = 0; level < levels.size(); ++level) {
      auto const& distribution = levels[level]->DistributionState();
      std::vector<std::vector<int>> by_box(distribution.local_size());
      for (int index = 0; index < owned.size(); ++index) {
        if (owned[index].level == level) {
          int const local_box = distribution.localindex(owned[index].box);
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
              local_box >= 0, "Probe owner must hold its grid block.");
          by_box[local_box].push_back(index);
        }
      }
      batches[level].resize(by_box.size());
      for (int box = 0; box < by_box.size(); ++box) {
        auto& batch = batches[level][box];
        batch.first = static_cast<int>(local_cells.size());
        batch.count = static_cast<int>(by_box[box].size());
        for (int index : by_box[box]) {
          auto const& probe = owned[index];
          local_cells.push_back({probe.cell[0], probe.cell[1], probe.cell[2]});
          local_positions.push_back(probe.position);
        }
      }
    }
    local_point_count = static_cast<int>(local_cells.size());
    device_cells.resize(local_cells.size());
    device_values.resize(field_count * local_cells.size() * buffer_steps);
    host_values.resize(field_count * local_cells.size() * buffer_steps);
    if (!local_cells.empty()) {
      amrex::Gpu::copy(amrex::Gpu::hostToDevice, local_cells.begin(),
                       local_cells.end(), device_cells.begin());
      amrex::Gpu::streamSynchronizeAll();
    }
    if (rank == root) {
      rank_point_counts.resize(amrex::ParallelDescriptor::NProcs());
    }
    BL_MPI_REQUIRE(MPI_Gather(&local_point_count, 1, MPI_INT,
                              rank_point_counts.data(), 1, MPI_INT, root,
                              communicator));
    if (rank == root) {
      int total = 0;
      for (int count : rank_point_counts) {
        total += count;
      }
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          total == point_count, "Probe ownership must cover every point.");
      rank_point_offsets.resize(rank_point_counts.size());
      for (int sender = 1; sender < rank_point_counts.size(); ++sender) {
        rank_point_offsets[sender] =
            rank_point_offsets[sender - 1] + rank_point_counts[sender - 1];
      }
      gathered_positions.resize(point_count);
    }
    BL_MPI_REQUIRE(
        MPI_Gatherv(local_positions.data(), local_point_count, MPI_INT,
                    gathered_positions.data(), rank_point_counts.data(),
                    rank_point_offsets.data(), MPI_INT, root, communicator));
    if (rank == root) {
      auto const partial = ProbeSeries::PartialOutputPath(final_output_path);
      if (exclusive) {
        // Claim the temporary name even if two jobs passed preflight together.
        auto* claim = std::fopen(partial.c_str(), "wx");
        bool const reserved = claim != nullptr && std::fclose(claim) == 0;
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            reserved, "Cannot reserve new probe output: " + partial);
        output.open(partial, std::ios::app);
      } else {
        output.open(partial);
      }
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          output.good(), "Cannot open probe series output: " +
                             ProbeSeries::PartialOutputPath(final_output_path));
      output << (legacy_header ? "reference_step" : "coarse_step")
             << ",time,point,x,y,z,level,level_step,i,j,k";
      for (auto const& field : fields) {
        output << ',' << field;
      }
      output << '\n' << std::setprecision(17);
    }
  }

  void RecordCoarseStep(int coarse_step) {
    if (coarse_step % interval_steps != 0) {
      return;
    }
    sample_events.push_back({coarse_step, coarse_step * levels[0]->TimeStep()});
    int const slot = static_cast<int>(sample_events.size()) - 1;
    amrex::Gpu::streamSynchronizeAll();
    for (int level = 0; level < levels.size(); ++level) {
      LaunchPointSampling(*levels[level], batches[level], device_cells.data(),
                          device_values.data(), slot, local_point_count,
                          field_count, field_indices);
    }
    amrex::Gpu::streamSynchronizeAll();
    if (sample_events.size() == buffer_steps) {
      Flush();
    }
  }

  void Flush() {
    int const slots = static_cast<int>(sample_events.size());
    if (slots == 0) {
      return;
    }
    int const value_count = field_count * local_point_count * slots;
    if (value_count > 0) {
      amrex::Gpu::copy(amrex::Gpu::deviceToHost, device_values.begin(),
                       device_values.begin() + value_count,
                       host_values.begin());
      amrex::Gpu::streamSynchronizeAll();
    }
    int const rank = amrex::ParallelDescriptor::MyProc();
    int const root = amrex::ParallelDescriptor::IOProcessorNumber();
    MPI_Comm const communicator = amrex::ParallelDescriptor::Communicator();
    std::vector<int> value_counts, value_offsets;
    std::vector<amrex::Real> gathered;
    if (rank == root) {
      int const ranks = amrex::ParallelDescriptor::NProcs();
      value_counts.resize(ranks);
      value_offsets.resize(ranks);
      int offset = 0;
      for (int sender = 0; sender < ranks; ++sender) {
        value_counts[sender] = rank_point_counts[sender] * slots * field_count;
        value_offsets[sender] = offset;
        offset += value_counts[sender];
      }
      gathered.resize(point_count * slots * field_count);
    }
    BL_MPI_REQUIRE(
        MPI_Gatherv(host_values.data(), value_count,
                    amrex::ParallelDescriptor::Mpi_typemap<amrex::Real>::type(),
                    gathered.data(), value_counts.data(), value_offsets.data(),
                    amrex::ParallelDescriptor::Mpi_typemap<amrex::Real>::type(),
                    root, communicator));
    if (rank == root) {
      std::vector<amrex::Real> ordered(gathered.size());
      for (int sender = 0; sender < rank_point_counts.size(); ++sender) {
        int const count = rank_point_counts[sender];
        for (int slot = 0; slot < slots; ++slot) {
          for (int local = 0; local < count; ++local) {
            int const point =
                gathered_positions[rank_point_offsets[sender] + local];
            int const source =
                value_offsets[sender] + field_count * (slot * count + local);
            int const target = field_count * (slot * point_count + point);
            std::copy_n(gathered.begin() + source, field_count,
                        ordered.begin() + target);
          }
        }
      }
      for (int slot = 0; slot < slots; ++slot) {
        for (int point = 0; point < point_count; ++point) {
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
          for (int component = 0; component < field_count; ++component) {
            output << ','
                   << ordered[field_count * (slot * point_count + point) +
                              component];
          }
          output << '\n';
        }
      }
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(output.good(),
                                       "Failed to write probe series output.");
    }
    sample_events.clear();
  }

  void Finish() {
    Flush();
    if (amrex::ParallelDescriptor::IOProcessor()) {
      output.close();
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(output.good(),
                                       "Failed to close probe series output.");
      std::error_code error;
      auto const partial = ProbeSeries::PartialOutputPath(final_output_path);
      if (exclusive) {
        // Same-directory link publishes complete bytes without replacing a
        // result created after preflight. Keep the partial on failure.
        std::filesystem::create_hard_link(partial, final_output_path, error);
      } else {
        std::filesystem::rename(partial, final_output_path, error);
      }
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          !error, "Cannot publish probe series output " + final_output_path +
                      ": " + error.message());
      if (exclusive) {
        std::filesystem::remove(partial, error);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!error, "Cannot remove " + partial +
                                                     ": " + error.message());
      }
    }
  }

  std::vector<LBM3D const*> levels;
  std::vector<PointLocation> all_points;
  std::vector<int> local_positions;
  std::vector<std::vector<BoxBatch>> batches;
  amrex::Gpu::DeviceVector<DeviceCell> device_cells;
  amrex::Gpu::DeviceVector<amrex::Real> device_values;
  std::vector<amrex::Real> host_values;
  std::vector<int> rank_point_counts;
  std::vector<int> rank_point_offsets;
  std::vector<int> gathered_positions;
  std::vector<std::string> fields;
  amrex::GpuArray<int, 4> field_indices{};
  int interval_steps = 1;
  int field_count = 0;
  bool legacy_header = false;
  bool exclusive;
  std::vector<SampleEvent> sample_events;
  std::ofstream output;
  std::string final_output_path;
  int buffer_steps = 1;
  int point_count = 0;
  int local_point_count = 0;
};

std::string ProbeSeries::PartialOutputPath(std::string const& output_path) {
  return output_path + ".partial";
}

ProbeSeries::ProbeSeries(std::vector<LBM3D const*> levels,
                         std::string const& input_path,
                         std::string const& output_path, int interval_steps,
                         std::vector<std::string> fields, bool legacy_output,
                         bool protect_files)
    : m_impl(std::make_unique<Impl>(std::move(levels), input_path, output_path,
                                    interval_steps, std::move(fields),
                                    legacy_output, protect_files)) {}

ProbeSeries::~ProbeSeries() = default;

void ProbeSeries::RecordCoarseStep(int coarse_step) {
  BL_PROFILE("LBM.ProbeSeries::RecordCoarseStep");
  m_impl->RecordCoarseStep(coarse_step);
}

void ProbeSeries::Finish() { m_impl->Finish(); }

} // namespace lbm3d
