#include <AMReX_BLProfiler.H>
#include "ReflectedTargetWriter.H"

#include "PostCollisionCellSampler.H"
#include "ReflectedTargetRows.H"
#include "SurfelGrid.H"

#include <D3Q19.H>

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_Math.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace lbm3d::ibm {

ReflectedTargetWriter::ReflectedTargetWriter(
    ReflectedTargetRows const& rows,
    std::vector<case_io::CellIndex> const& sample_cells,
    DistributionFab const& distribution, std::size_t route_count,
    bool wall_guard, std::vector<Key>* keys, bool assemble)
    : m_wall_guard(wall_guard) {
  auto const& boxes = distribution.boxArray();
  auto const& mapping = distribution.DistributionMap();
  int const rank = amrex::ParallelDescriptor::MyProc();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      route_count <= std::size_t(std::numeric_limits<int>::max()) &&
          sample_cells.size() <= std::size_t(std::numeric_limits<int>::max()),
      "Too many reflected routes or cells for GPU slot indices.");
  std::map<case_io::CellIndex, int> cell_indices;
  for (std::size_t index = 0; index < sample_cells.size(); ++index) {
    cell_indices.emplace(sample_cells[index], static_cast<int>(index));
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      rows.Rows().size() <= std::size_t(std::numeric_limits<int>::max()),
      "Too many reflected slots for GPU writer indices.");
  std::map<std::pair<int, int>, int> implicit_indices;
  std::map<int, std::vector<SlotJob>> by_box;
  std::map<int, std::vector<Key>> addresses;
  for (auto const& row : rows.Rows()) {
    amrex::IntVect const slot(
        AMREX_D_DECL(row.slot_cell[0], row.slot_cell[1], row.slot_cell[2]));
    auto const intersections = boxes.intersections(amrex::Box(slot, slot));
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        intersections.size() == 1 &&
            mapping[intersections.front().first] == rank &&
            row.first_route >= 0 && row.end_route >= row.first_route &&
            std::size_t(row.end_route) <= route_count,
        "Reflected target row must own one valid AA slot and route range.");
    SlotJob job;
    job.slot_cell = row.slot_cell;
    job.local_box = distribution.localindex(intersections.front().first);
    job.slot_component = row.slot_component;
    job.first_route = row.first_route;
    job.end_route = row.end_route;
    job.implicit_volume = row.implicit_volume;
    job.target_volume = row.target_volume;
    job.rest_weight = double(d3q19::weight_numerators[row.outgoing_direction]) /
                      double(d3q19::weight_denominator);
    if (assemble && row.has_implicit_predecessor) {
      std::pair<int, int> const key{
          cell_indices.at(row.implicit_predecessor_cell),
          row.outgoing_direction};
      auto [entry, inserted] = implicit_indices.try_emplace(
          key, static_cast<int>(m_implicit_requests.size()));
      if (inserted) {
        m_implicit_requests.push_back(
            {key.first, key.second, row.implicit_predecessor_cell});
      }
      job.implicit_sample_index = entry->second;
    }
    by_box[intersections.front().first].push_back(job);
    if (keys)
      addresses[intersections.front().first].push_back(
          {row.target_cell[0], row.target_cell[1], row.target_cell[2],
           row.outgoing_direction});
  }
  std::vector<SlotJob> ordered;
  for (auto const& entry : by_box) {
    auto const& jobs = entry.second;
    ordered.insert(ordered.end(), jobs.begin(), jobs.end());
    if (keys) {
      auto const& ids = addresses.at(entry.first);
      keys->insert(keys->end(), ids.begin(), ids.end());
    }
  }
  m_target_boxes = by_box.size();
  m_jobs.resize(ordered.size());
  if (assemble)
    m_route_masses.resize(route_count);
  m_sample_count = sample_cells.size();
  if (!m_implicit_requests.empty()) {
    m_device_requests.resize(m_implicit_requests.size());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, m_implicit_requests.begin(),
                     m_implicit_requests.end(), m_device_requests.begin());
  }
  if (!m_implicit_requests.empty() || m_wall_guard) {
    m_first_failure.resize(1);
    m_host_failure.resize(1);
  }
  m_implicit_values.resize(m_implicit_requests.size());
  if (!ordered.empty()) {
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, ordered.begin(), ordered.end(),
                     m_jobs.begin());
  }
}

void ReflectedTargetWriter::PrepareImplicit(
    amrex::Gpu::DeviceVector<PostCollisionCellValues> const& cell_values) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      cell_values.size() == m_sample_count,
      "Reflected target input must match its static row plan.");
  int const count = static_cast<int>(m_device_requests.size());
  if (count) {
    auto const* requests = m_device_requests.data();
    auto const* samples = cell_values.data();
    auto* implicit = m_implicit_values.data();
    auto* first_failure = m_first_failure.data();
    m_host_failure[0] = count;
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, m_host_failure.begin(),
                          m_host_failure.end(), m_first_failure.begin());
    amrex::ParallelFor(count, [=] AMREX_GPU_DEVICE(int i) noexcept {
      auto const& request = requests[i];
      double const population =
          samples[request.sample_index].populations[request.direction];
      if (!amrex::Math::isfinite(population) || population < 0.0) {
        amrex::Gpu::Atomic::Min(first_failure, i);
      }
      implicit[i] = population;
    });
    amrex::Gpu::copyAsync(amrex::Gpu::deviceToHost, m_first_failure.begin(),
                          m_first_failure.end(), m_host_failure.begin());
  }
  // Finish route reordering even on ranks without implicit predecessors.
  amrex::Gpu::streamSynchronizeAll();
  if (count && m_host_failure[0] != count) {
    auto const& request = m_implicit_requests[m_host_failure[0]];
    throw std::runtime_error(
        "Invalid postcollision implicit predecessor population at cell=(" +
        std::to_string(request.cell[0]) + "," +
        std::to_string(request.cell[1]) + "," +
        std::to_string(request.cell[2]) +
        ") q=" + std::to_string(request.direction) +
        "; check the previous AA step and its boundary or Surfel inputs.");
  }
}

namespace {
AMREX_GPU_DEVICE AMREX_FORCE_INLINE double
RowMass(ReflectedTargetWriter::SlotJob const& job,
        double const* implicit_values, double const* route_masses) noexcept {
  double mass = 0.0;
  if (job.implicit_sample_index >= 0) {
    mass = job.implicit_volume * implicit_values[job.implicit_sample_index];
  }
  for (int route = job.first_route; route < job.end_route; ++route) {
    mass += route_masses[route];
  }

  return mass;
}
} // namespace
void ReflectedTargetWriter::Assemble(Masses& mass) const {
  AMREX_ALWAYS_ASSERT(mass.size() == m_jobs.size());
  auto const* jobs = m_jobs.data();
  auto const* implicit = m_implicit_values.data();
  auto const* routes = m_route_masses.data();
  auto* out = mass.data();
  amrex::ParallelFor(int(m_jobs.size()), [=] AMREX_GPU_DEVICE(int i) noexcept {
    out[i] = RowMass(jobs[i], implicit, routes);
  });
}
void ReflectedTargetWriter::Apply(DistributionFab& state,
                                  Masses const* prepared) {
  if (prepared) {
    AMREX_ALWAYS_ASSERT(m_wall_guard && prepared->size() == m_jobs.size());
    Store<true>(state, prepared->data());
  } else
    Store<false>(state, nullptr);
}
template <bool prepared>
void ReflectedTargetWriter::Store(DistributionFab& state,
                                  double const* masses) {
  BL_PROFILE("LBM.ReflectedTargetWriter::Apply");
  auto const* jobs = m_jobs.data();
  auto const* route_masses = m_route_masses.data();
  auto const* implicit_values = m_implicit_values.data();
  int const count = static_cast<int>(m_jobs.size());
  if (count != 0) {
    auto const fields = state.arrays();
    auto* failure = m_wall_guard ? m_first_failure.data() : nullptr;
    if (m_wall_guard) {
      m_host_failure[0] = count;
      amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, m_host_failure.begin(),
                            m_host_failure.end(), m_first_failure.begin());
    }
    amrex::ParallelFor(count, [=] AMREX_GPU_DEVICE(int index) noexcept {
      SlotJob const& job = jobs[index];
      double const mass = prepared
                              ? masses[index]
                              : RowMass(job, implicit_values, route_masses);
      auto const stored =
          EncodePopulation(mass / job.target_volume, job.rest_weight);
      if (failure) {
        double const decoded = DecodePopulation(stored, job.rest_weight);
        if (!(decoded > 0.) || !amrex::Math::isfinite(decoded)) {
          amrex::Gpu::Atomic::Min(failure, index);
          return;
        }
      }
      fields[job.local_box](job.slot_cell[0], job.slot_cell[1],
                            job.slot_cell[2], job.slot_component) = stored;
    });
    if (m_wall_guard)
      amrex::Gpu::copyAsync(amrex::Gpu::deviceToHost, m_first_failure.begin(),
                            m_first_failure.end(), m_host_failure.begin());
  }
  amrex::Gpu::streamSynchronizeAll();
  if (m_wall_guard && count && m_host_failure[0] != count)
    throw std::runtime_error(
        "Nonpositive or nonfinite decoded EB2 population at local AA job " +
        std::to_string(m_host_failure[0]) + ". Check boundary reconstruction.");
}

} // namespace lbm3d::ibm
