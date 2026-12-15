#include "CurvedWallSampler.H"
#include <PhysicalPopulations.H>
#include <WallLaw.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_Reduce.H>
#include <AMReX_Print.H>
#include <algorithm>
#include <map>
#include <set>
#include <limits>
#include <stdexcept>
namespace lbm3d::ibm {
namespace mpi = amrex::ParallelDescriptor;
namespace {
int Count(std::size_t size) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(size <= std::numeric_limits<int>::max(),
                                   "Too many curved wall sample indices");
  return static_cast<int>(size);
}
template <class T>
void Upload(std::vector<T> const& src, amrex::Gpu::DeviceVector<T>& dst) {
  dst.resize(src.size());
  if (!src.empty())
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, src.begin(), src.end(),
                     dst.begin());
}
} // namespace
void CurvedWallSampler::Peers::Allocate() {
  std::size_t total = 0;
  for (int count : counts) {
    AMREX_ALWAYS_ASSERT(count >= 0);
    if (count)
      active.push_back(Count(offsets.size()));
    offsets.push_back(Count(total));
    total += count;
  }
  Count(total * 4);
  buffer.resize(total);
}
CurvedWallSampler::CurvedWallSampler(
    std::vector<case_io::WallStencil> const& stencils,
    DistributionFab const& state)
    : m_tag(mpi::SeqNum()), m_failed(1), m_status(1) {
  auto const& boxes = state.boxArray();
  auto const& mapping = state.DistributionMap();
  auto box = [&](Cell const& c) {
    amrex::IntVect index(c);
    auto hits = boxes.intersections(amrex::Box(index, index));
    AMREX_ALWAYS_ASSERT(hits.size() == 1);
    return hits.front().first;
  };
  int const rank = mpi::MyProc(), ranks = mpi::NProcs();
  std::vector<std::set<Cell>> need(ranks);
  for (auto const& row : stencils)
    for (auto const& e : row.support)
      need[mapping[box(e.cell)]].insert(e.cell);
  std::vector<Cell> remote;
  m_recv.counts.resize(ranks);
  m_send.counts.resize(ranks);
  for (int p = 0; p < ranks; ++p)
    if (p != rank) {
      m_recv.counts[p] = Count(need[p].size());
      remote.insert(remote.end(), need[p].begin(), need[p].end());
    }
  auto comm = mpi::Communicator();
  BL_MPI_REQUIRE(MPI_Alltoall(m_recv.counts.data(), 1, MPI_INT,
                              m_send.counts.data(), 1, MPI_INT, comm));
  m_recv.Allocate();
  m_send.Allocate();
  std::vector<Cell> requests(m_send.buffer.size());
  MPI_Datatype triplet;
  static_assert(sizeof(Cell) == 3 * sizeof(int));
  BL_MPI_REQUIRE(MPI_Type_contiguous(3, MPI_INT, &triplet));
  BL_MPI_REQUIRE(MPI_Type_commit(&triplet));
  BL_MPI_REQUIRE(MPI_Alltoallv(remote.data(), m_recv.counts.data(),
                               m_recv.offsets.data(), triplet, requests.data(),
                               m_send.counts.data(), m_send.offsets.data(),
                               triplet, comm));
  BL_MPI_REQUIRE(MPI_Type_free(&triplet));
  // A cell used by several peers or local stencils is decoded once.
  std::map<Cell, int> slots;
  std::vector<Source> sources;
  need[rank].insert(requests.begin(), requests.end());
  for (auto const& cell : need[rank]) {
    int local = state.localindex(box(cell));
    AMREX_ALWAYS_ASSERT(local >= 0);
    slots.emplace(cell, Count(sources.size()));
    sources.push_back({cell, local});
  }
  std::vector<int> exports;
  for (auto const& cell : requests)
    exports.push_back(slots.at(cell));
  for (auto const& cell : remote)
    slots.emplace(cell, Count(slots.size()));
  std::vector<Link> links;
  std::vector<Row> rows;
  for (auto const& row : stencils) {
    int begin = Count(links.size());
    for (auto const& e : row.support)
      links.push_back({slots.at(e.cell), e.weight});
    rows.push_back(
        {row.normal, row.area, row.distance, begin, Count(links.size())});
    m_facets.push_back(row.facet);
  }
  Upload(sources, m_sources);
  Upload(exports, m_exports);
  Upload(rows, m_rows);
  Upload(links, m_links);
  Count(slots.size());
  Count(rows.size());
  m_values.resize(slots.size());
  m_packed.resize(exports.size());
  m_targets.resize(rows.size());
  m_pending.reserve(m_recv.active.size() + m_send.active.size());
  amrex::Long stats[] = {
      Count(rows.size()),
      Count(sources.size()),
      Count(links.size()),
      Count(remote.size()),
      Count(requests.size()),
      static_cast<amrex::Long>(
          m_values.size() * sizeof(Macro) + m_packed.size() * sizeof(Macro) +
          m_rows.size() * sizeof(Row) + m_links.size() * sizeof(Link) +
          m_targets.size() * sizeof(Target) +
          m_sources.size() * sizeof(Source) + m_exports.size() * sizeof(int) +
          sizeof(int))};
  amrex::Long peaks[6];
  std::copy_n(stats, 6, peaks);
  mpi::ReduceLongSum(stats, 6);
  mpi::ReduceLongMax(peaks, 6);
  AMREX_ALWAYS_ASSERT(stats[0] > 0 && stats[3] == stats[4]);
  amrex::Print() << "LBM_IBM_WALL_SAMPLING facets=" << stats[0]
                 << " sources=" << stats[1] << " links=" << stats[2]
                 << " remote=" << stats[3] << " max_recv=" << peaks[3]
                 << " max_send=" << peaks[4] << " max_facets=" << peaks[0]
                 << " max_sources=" << peaks[1] << " device_bytes=" << stats[5]
                 << " max_device_bytes=" << peaks[5] << "\n";
}
void CurvedWallSampler::Prepare(DistributionFab const& state,
                                PhysicalPopulationReader const& physical,
                                double tau) {
  BL_PROFILE("LBM.CurvedWallSampler::Prepare");
  static_assert(sizeof(Macro) == 4 * sizeof(double));
  auto comm = mpi::Communicator();
  m_pending.clear();
  for (int p : m_recv.active)
    BL_MPI_REQUIRE(MPI_Irecv(m_recv.buffer.data() + m_recv.offsets[p],
                             4 * m_recv.counts[p], MPI_DOUBLE, p, m_tag, comm,
                             &m_pending.emplace_back()));
  auto const fields = state.const_arrays();
  auto const* sources = m_sources.data();
  auto* values = m_values.data();
  amrex::ParallelFor(Count(m_sources.size()),
                     [=] AMREX_GPU_DEVICE(int i) noexcept {
                       auto const s = sources[i];
                       auto const& c = s.cell;
                       auto const m = physical.ReadFixedMoments(
                           fields[s.local], s.local, c[0], c[1], c[2]);
                       values[i] = {m.rho, {m.ux, m.uy, m.uz}};
                     });
  if (!m_packed.empty()) {
    auto const* exports = m_exports.data();
    auto* out = m_packed.data();
    amrex::ParallelFor(
        Count(m_packed.size()),
        [=] AMREX_GPU_DEVICE(int i) noexcept { out[i] = values[exports[i]]; });
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, m_packed.begin(), m_packed.end(),
                     m_send.buffer.begin());
  }
  for (int p : m_send.active)
    BL_MPI_REQUIRE(MPI_Isend(m_send.buffer.data() + m_send.offsets[p],
                             4 * m_send.counts[p], MPI_DOUBLE, p, m_tag, comm,
                             &m_pending.emplace_back()));
  if (!m_pending.empty())
    BL_MPI_REQUIRE(MPI_Waitall(Count(m_pending.size()), m_pending.data(),
                               MPI_STATUSES_IGNORE));
  if (!m_recv.buffer.empty())
    amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, m_recv.buffer.begin(),
                          m_recv.buffer.end(),
                          m_values.begin() + m_sources.size());
  auto const* rows = m_rows.data();
  auto const* links = m_links.data();
  auto* targets = m_targets.data();
  int const count = Count(m_rows.size());
  auto* failed = m_failed.data();
  // Lattice distance is in finest cells. Use molecular viscosity, without SGS.
  double const nu = (tau - 0.5) / 3.;
  m_status[0] = count;
  amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, m_status.begin(),
                        m_status.end(), m_failed.begin());
  amrex::ParallelFor(count, [=] AMREX_GPU_DEVICE(int i) noexcept {
    auto const row = rows[i];
    double rho = 0, normal = 0, squared = 0;
    Point u{};
    for (int j = row.begin; j < row.end; ++j) {
      auto const link = links[j];
      auto const m = values[link.slot];
      rho += m.rho * link.weight;
      for (int d = 0; d < 3; ++d)
        u[d] += link.weight * m.velocity[d];
    }
    for (int d = 0; d < 3; ++d)
      normal += u[d] * row.normal[d];
    for (int d = 0; d < 3; ++d) {
      u[d] -= normal * row.normal[d];
      squared += u[d] * u[d];
    }
    double speed = ::sqrt(squared);
    auto const wall = SurfaceWallLaw::Solve(speed, row.distance, nu, rho);
    if (!wall.converged) {
      amrex::Gpu::Atomic::Min(failed, i);
      return;
    }
    Point target{};
    if (speed > 0)
      for (int d = 0; d < 3; ++d)
        target[d] = -row.area * wall.stress_magnitude * u[d] / speed;
    targets[i] = {target, wall.stress_magnitude, rho};
  });
  amrex::Gpu::copyAsync(amrex::Gpu::deviceToHost, m_failed.begin(),
                        m_failed.end(), m_status.begin());
}
void CurvedWallSampler::Check() const {
  // Ranks without reflected source jobs may skip the transport sync.
  // The status copy is on the current stream, so no rank barrier is needed.
  amrex::Gpu::streamSynchronize();
  if (m_status[0] != Count(m_facets.size())) {
    auto const& c = m_facets.at(m_status[0]);
    throw std::runtime_error("Invalid Spalding sample at EB2 facet " +
                             std::to_string(c[0]) + "," + std::to_string(c[1]) +
                             "," + std::to_string(c[2]));
  }
}
std::array<double, 4> CurvedWallSampler::LocalSummary() const {
  if (m_rows.empty())
    return {};
  amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum,
                   amrex::ReduceOpSum>
      op;
  amrex::ReduceData<double, double, double, double> data(op);
  auto const* targets = m_targets.data();
  op.eval(Count(m_rows.size()), data,
          [=] AMREX_GPU_DEVICE(int i) noexcept
              -> amrex::GpuTuple<double, double, double, double> {
            auto const t = targets[i];
            return {t.impulse[0], t.impulse[1], t.impulse[2], t.stress};
          });
  auto const sums = data.value();
  return {amrex::get<0>(sums), amrex::get<1>(sums), amrex::get<2>(sums),
          amrex::get<3>(sums)};
}
} // namespace lbm3d::ibm
