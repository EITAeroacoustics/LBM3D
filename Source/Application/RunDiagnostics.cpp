#include <SampleStorage.H>
#include "RunDiagnostics.H"
#include "ScientificOutput.H"
#include "GridFrame.H"
#include <CollectiveCallback.H>
#include "OutputMask.H"

#include "ProbeSeries.H"
#include "SamplePlane.H"
#include "SamplePoints.H"
#include "StateMetrics.H"
#include "StateSummary.H"

#if LBM_ENABLE_TEST_HOOKS
#include "StateStream.H"
#include <MpiProfile.H>
#endif

#include <PhysicalStateDiagnosticsPlan.H>
#include <RunControl.H>
#include <FixedHierarchyDriver.H>
#include <LBM3D.H>
#include <PhysicalPopulations.H>
#include <WallEdge.H>

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <map>
#include <memory>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace lbm3d {

namespace {

struct WallExchange {
  double x = 0., z = 0., mass = 0.;
};

// Select the face outside the loop so that all five stencil offsets and
// weights fold at compile time. Retain the original D3Q19 summation order.
template <int Normal, class Arrivals>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE WallExchange MeasureWallExchange(
    PhysicalPopulationReader const& reader,
    amrex::Array4<Population const> const& stored, Arrivals const& arrived,
    bool centered, int face, amrex::Array4<amrex::Real const> const& patch,
    int i, int j, int k) noexcept {
  constexpr auto directions = d3q19::OutgoingFaceDirections(1, Normal);
  constexpr auto cx = d3q19::cx;
  constexpr auto cz = d3q19::cz;
  WallExchange result;
  for (int link = 0; link < 1 + d3q19::tangential_directions_per_face; ++link) {
    int const q = directions[link];
    auto const pair = reader.ReadPlanarWallPair(stored, i, j, k, q);
    if (!centered) {
      double const total = pair.outgoing + pair.reflected;
      result.x += cx[q] * total;
      result.z += cz[q] * total;
      result.mass += pair.outgoing - pair.reflected;
      continue;
    }
    // Compare at the receiver. Free tangential streaming transfers
    // momentum between wall cells without applying a wall impulse.
    int const x = i + cx[q], z = k + cz[q];
    double routed;
    if (patch.contains(x, j, z)) {
      constexpr auto mirrored = d3q19::specular_directions[1];
      constexpr auto opposite = d3q19::opposite;
      int const origin = mirrored[opposite[q]];
      routed = reader.ReadPlanarWallPair(stored, x, j, z, origin).outgoing;
    } else {
      // Normal links never leave the patch. Reuse the completed edge copy.
      int const lane = (Normal < 0 ? 0 : 4) + link - 1;
      routed =
          DecodePopulation(wall_edge::Unpack<Population>(
                               arrived[4 * face + link - 1], i, lane, k, 0),
                           1. / 36);
    }
    double const delta = pair.reflected - routed;
    result.x += cx[q] * delta;
    result.z += cz[q] * delta;
    result.mass -= delta;
  }
  return result;
}

using WallValues = amrex::GpuArray<double, 6>;
using WallReduction = amrex::GpuTuple<double, double, double, double, double,
                                      double, double, double, double, double>;

// Requested and delivered x,z impulses, then peak shear error and leakage.
// A one-step reduction starts at zero just like the first step of a window.
struct WallStep {
  PhysicalPopulationReader reader;
  amrex::MultiArray4<Population const> arrays;
  amrex::MultiArray4<amrex::Real const> source;
  amrex::MultiArray4<int const> arrived;
  int const* local_boxes;
  int low;
  bool centered;

  AMREX_GPU_DEVICE AMREX_FORCE_INLINE WallValues
  operator()(int face, int i, int j, int k,
             amrex::Array4<amrex::Real> const& previous = {},
             bool first = true) const noexcept {
    auto const& stored = arrays[local_boxes[face]];
    auto const exchange =
        j == low ? MeasureWallExchange<-1>(reader, stored, arrived, centered,
                                           face, source[face], i, j, k)
                 : MeasureWallExchange<1>(reader, stored, arrived, centered,
                                          face, source[face], i, j, k);
    // The delivered shear is centered at the receiver. Its periodic
    // integral equals the original Spalding request on each wall.
    auto const shear =
        centered ? wall_edge::CenteredStress(source[face], arrived, face,
                                             j == low ? 0 : 1, i, j, k)
                 : amrex::GpuArray<amrex::Real, 2>{source[face](i, j, k, 0),
                                                   source[face](i, j, k, 1)};
    double const dx = exchange.x + shear[0];
    double const dz = exchange.z + shear[1];
    WallValues totals{-shear[0],
                      -shear[1],
                      exchange.x,
                      exchange.z,
                      amrex::max(std::abs(dx), std::abs(dz)),
                      std::abs(exchange.mass)};
    // Load each previous value only after measuring the current wall links.
    for (int c = 0; c < 4; ++c)
      totals[c] = (first ? 0. : previous(i, j, k, c)) + totals[c];
    for (int c = 4; c < 6; ++c)
      totals[c] = amrex::max(first ? 0. : previous(i, j, k, c), totals[c]);
    return totals;
  }
};

// Use the wall owner's copy of the applied request and its completed AA
// links. No extra sampling exchange is needed, even for remote requests.
class PlanarWallObserver final : public StepObserver {
public:
  PlanarWallObserver(int interval, int layer, double nu)
      : m_interval(interval), m_layer(layer), m_nu(nu) {}

  void Initialize(Levels const& levels) override {
    AMREX_ALWAYS_ASSERT(levels.size() == 1);
    m_begin = levels.front()->Step();
  }

  void AfterStep(Levels const& levels) override {
    auto const& solver = *levels.front();
    auto const wall = solver.LastPlanarWall();
    auto const* stress = wall.stress;
    auto const arrays = solver.DistributionState().const_arrays();
    auto const reader = solver.MakePhysicalPopulationReader();
    int const low = solver.DomainGeometry().Domain().smallEnd(1);
    AMREX_ALWAYS_ASSERT(stress);
    bool const centered = wall.arrivals != nullptr;
    using Edges = decltype(wall.arrivals->const_arrays());
    auto const arrived = centered ? wall.arrivals->const_arrays() : Edges{};
    WallStep const measure{reader,  arrays,           stress->const_arrays(),
                           arrived, wall.local_boxes, low,
                           centered};
    if (m_interval == 1) {
      // ParReduce completes the borrowed reads before returning the host tuple.
      ReduceWindow(solver, *stress, measure);
      return;
    }
    if (!m_sum.isDefined())
      m_sum.define(stress->boxArray(), stress->DistributionMap(), 6, 0);
    bool const first = solver.Step() == m_begin + 1;
    auto const sum = m_sum.arrays();
    amrex::ParallelFor(
        m_sum, [=] AMREX_GPU_DEVICE(int face, int i, int j, int k) noexcept {
          auto const& totals = sum[face];
          auto const current = measure(face, i, j, k, totals, first);
          for (int c = 0; c < 6; ++c)
            totals(i, j, k, c) = current[c];
        });
    // Release the borrowed face data before the next AA advance.
    amrex::Gpu::streamSynchronize();
    if (solver.Step() % m_interval == 0)
      Flush(solver);
  }

  void BeforeCheckpoint(Levels const& levels) override {
    Flush(*levels.front());
  }
  void Finish(Levels const& levels) override { Flush(*levels.front()); }

  void Flush(LBM3D const& solver) {
    if (solver.Step() == m_begin)
      return;
    auto const sum = m_sum.const_arrays();
    auto const read = [=] AMREX_GPU_DEVICE(int face, int i, int j,
                                           int k) noexcept -> WallValues {
      auto const& totals = sum[face];
      return {totals(i, j, k, 0), totals(i, j, k, 1), totals(i, j, k, 2),
              totals(i, j, k, 3), totals(i, j, k, 4), totals(i, j, k, 5)};
    };
    ReduceWindow(solver, m_sum, read);
  }

  template <class Read>
  void ReduceWindow(LBM3D const& solver, amrex::MultiFab const& layout,
                    Read read) {
    int const low = solver.DomainGeometry().Domain().smallEnd(1);
    using Sum = amrex::ReduceOpSum;
    using Max = amrex::ReduceOpMax;
    auto const local = amrex::ParReduce(
        amrex::TypeList<Sum, Sum, Sum, Sum, Sum, Sum, Sum, Sum, Max, Max>{},
        amrex::TypeList<double, double, double, double, double, double, double,
                        double, double, double>{},
        layout, amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(int face, int i, int j,
                             int k) noexcept -> WallReduction {
          auto const v = read(face, i, j, k);
          if (j == low)
            return {v[0], v[1], 0., 0., v[2], v[3], 0., 0., v[4], v[5]};
          return {0., 0., v[0], v[1], 0., 0., v[2], v[3], v[4], v[5]};
        });
    Report(solver, local);
  }

private:
  void Report(LBM3D const& solver, WallReduction const& local) {
    int const end = solver.Step();
    auto const& domain = solver.DomainGeometry().Domain();
    double values[] = {amrex::get<0>(local), amrex::get<1>(local),
                       amrex::get<2>(local), amrex::get<3>(local),
                       amrex::get<4>(local), amrex::get<5>(local),
                       amrex::get<6>(local), amrex::get<7>(local)};
    double maxima[] = {amrex::get<8>(local), amrex::get<9>(local)};
    namespace pd = amrex::ParallelDescriptor;
    pd::ReduceRealSum(values, 8, pd::IOProcessorNumber());
    pd::ReduceRealMax(maxima, 2, pd::IOProcessorNumber());
    if (pd::IOProcessor()) {
      double const area = double(domain.length(0)) * domain.length(2);
      for (auto& value : values)
        value /= area * (end - m_begin);
      amrex::Print() << std::setprecision(17)
                     << "PLANAR_WALL_TARGET begin=" << m_begin << " end=" << end
                     << " duration=" << (end - m_begin) * solver.TimeStep()
                     << " low_x=" << values[0] << " low_z=" << values[1]
                     << " high_x=" << values[2] << " high_z=" << values[3]
                     << '\n';
      amrex::Print() << std::setprecision(17)
                     << "PLANAR_WALL_ACTUAL begin=" << m_begin << " end=" << end
                     << " duration=" << (end - m_begin) * solver.TimeStep()
                     << " low_x=" << values[4] << " low_z=" << values[5]
                     << " high_x=" << values[6] << " high_z=" << values[7]
                     << " max_abs_error=" << maxima[0]
                     << " max_abs_mass=" << maxima[1] << '\n';
      // Wall units use the magnitude of the measured window-mean vector
      // with reference density one. Reversal within the window can cancel.
      double const low_friction = std::sqrt(std::hypot(values[4], values[5]));
      double const high_friction = std::sqrt(std::hypot(values[6], values[7]));
      double const scale = solver.DomainGeometry().CellSize(1) / m_nu;
      amrex::Print() << std::setprecision(17)
                     << "PLANAR_WALL_UNITS begin=" << m_begin << " end=" << end
                     << " rho_ref=1 layer=" << m_layer
                     << " low_u_tau=" << low_friction
                     << " high_u_tau=" << high_friction
                     << " low_first_y_plus=" << 0.5 * scale * low_friction
                     << " high_first_y_plus=" << 0.5 * scale * high_friction
                     << " low_sample_y_plus="
                     << (m_layer - 0.5) * scale * low_friction
                     << " high_sample_y_plus="
                     << (m_layer - 0.5) * scale * high_friction << '\n';
    }
    m_begin = end;
  }

  int m_interval, m_layer, m_begin = 0;
  double m_nu;
  amrex::MultiFab m_sum;
};

// One observer handles all probe groups so their gathers remain batched.
// The checkpoint writer still owns publication of the probe index.
class ProbeObserver final : public StepObserver {
public:
  ProbeObserver(DiagnosticsConfig const& config, PreparedDiagnostics& prepared,
                bool protect_files, std::string& segments,
                std::weak_ptr<ProbeSeries::Plan const>& final_points)
      : m_config(config), m_final_points(final_points),
        m_plans(std::move(prepared.probes)), m_protect_files(protect_files),
        m_segments(segments), m_report_storage(config.report_storage) {}

  void Initialize(Levels const& levels) override {
    AMREX_ALWAYS_ASSERT(m_config.probe_groups.size() == m_plans.groups.size());
    SampleStorage bytes;
    std::vector<std::shared_ptr<ProbeSeries::Plan const>> plans(
        m_plans.inputs.size());
    m_series.reserve(m_config.probe_groups.size());
    for (std::size_t i = 0; i < m_config.probe_groups.size(); ++i) {
      auto const& group = m_config.probe_groups[i];
      auto const input = m_plans.groups[i].input;
      if (!plans[input])
        plans[input] =
            ProbeSeries::Bind(levels, std::move(m_plans.inputs[input]), bytes);
      if (group.input == m_config.sample_points_input &&
          group.linear == m_config.sample_points_linear)
        m_final_points = plans[input];
      m_series.push_back(std::make_unique<ProbeSeries>(
          plans[input], m_buffers, group.output, m_plans.groups[i],
          group.fields, m_protect_files));
    }
    ProbeSeries::PrepareBatches(m_series);
    bytes.host += m_plans.location_bytes;
    m_plans = {};
    if (m_report_storage) {
      bytes.host += CapacityBytes(m_series);
      for (auto const& series : m_series)
        series->AddStorage(bytes);
      // One rank receives directly in pinned memory. Otherwise only
      // the local download is pinned, and root gathers in pageable memory.
      bytes.pinned += CapacityBytes(m_buffers.local);
      if (amrex::ParallelDescriptor::NProcs() == 1)
        bytes.pinned += CapacityBytes(m_buffers.received);
      else
        bytes.host += CapacityBytes(m_buffers.received);
      bytes.Report("probes");
    }
  }

  void AfterStep(Levels const& levels) override {
    ProbeSeries::RecordCoarseStep(m_series, levels.front()->Step(),
                                  levels.front()->TimeStep());
  }

  void BeforeCheckpoint(Levels const&) override {
    std::ostringstream index;
    index
        << "LBM3D_PROBES_V2 group interval_steps last_step bytes output_file\n";
    for (std::size_t i = 0; i < m_series.size(); ++i)
      m_series[i]->FlushCheckpoint(index, m_config.probe_groups[i].name);
    m_segments = index.str();
  }

  void Finish(Levels const&) override {
    for (auto& group : m_series)
      group->Finish();
  }

private:
  DiagnosticsConfig const& m_config;
  std::weak_ptr<ProbeSeries::Plan const>& m_final_points;
  PreparedDiagnostics::ProbePlans m_plans;
  bool m_protect_files;
  std::string& m_segments;
  bool m_report_storage;
  PointBuffers m_buffers;
  std::vector<std::unique_ptr<ProbeSeries>> m_series;
};

} // namespace

std::unique_ptr<StepObserver> MakePlanarWallObserver(int interval, int layer,
                                                     double nu) {
  return std::make_unique<PlanarWallObserver>(interval, layer, nu);
}

// Config owns the paths. The plan holds only active planes in configured
// order and their reusable mesh workspaces, shared by snapshot and series.
struct RunDiagnostics::FieldPlan {
  struct Plane {
    DiagnosticsConfig::SamplePlaneRequest const& request;
    PlanePlan workspace;
  };
  std::vector<Plane> planes;
  FieldReadback readback;
  amrex::Vector<GridLevel> frame;
  VolumeRequest const& volume;
  VolumePlan volume_plan;

  explicit FieldPlan(DiagnosticsConfig const& config) : volume(config.volume) {
    for (auto const& request : config.sample_planes)
      if (!request.path.empty())
        planes.push_back({request, {}});
  }

  void Write(StepObserver::Levels const& levels,
             std::vector<amrex::BoxArray> const& covered,
             OutputMask const& mask, int first) {
    // The fixed hierarchy is bound after construction. Retain only the
    // descriptor capacity, never a reader across an AA phase change.
    AMREX_ALWAYS_ASSERT(!levels.empty() && frame.empty());
    if (frame.capacity() < levels.size())
      detail::CollectiveCallback(amrex::ParallelDescriptor::Communicator(),
                                 "grid frame", levels.front()->Step(),
                                 [&] { frame.reserve(levels.size()); });
    struct EndFrame {
      amrex::Vector<GridLevel>& levels;
      ~EndFrame() { levels.clear(); }
    } release{frame};
    for (auto const* level : levels)
      frame.push_back({level->DomainGeometry(), level->DistributionState(),
                       level->MakePhysicalPopulationReader(), level->Step(),
                       level->Time()});
    for (auto& [request, workspace] : planes)
      WriteNativePlane(frame, covered, request.axis, request.index,
                       request.path, mask, workspace, readback, first);
    if (!volume.prefix.empty())
      volume_plan.Write(volume, frame, covered, mask, readback, first);
  }

  // The first frame binds all immutable tile plans and uses the shared
  // readback for every field. Later frames reuse these same allocations.
  SampleStorage Storage(bool report) const {
    SampleStorage bytes;
    bytes.host = ArrayCapacity::Sum(CapacityBytes(planes, frame),
                                    readback.encoding.CapacityBytes());
    bytes.pinned = CapacityBytes(readback.host);
    bytes.device = readback.DeviceCapacityBytes();
    for (auto const& plane : planes) {
      bytes.Add({CapacityBytes(plane.workspace.tiles)});
      bytes.Add({0, 0, CapacityBytes(plane.workspace.visible)});
      for (auto const& tile : plane.workspace.tiles)
        bytes.Add({CapacityBytes(tile.kinds)});
    }
    volume_plan.AddStorage(bytes);
    if (report)
      bytes.Report("grid");
    return bytes;
  }
  void Publish() const {
    for (auto const& plane : planes)
      PublishSeries(plane.request.path);
    if (!volume.prefix.empty())
      volume_plan.Publish(volume);
  }
};

RunDiagnostics::RunDiagnostics(DiagnosticsConfig const& config,
                               PreparedDiagnostics& prepared,
                               StepObserver::Levels& levels, bool protect_files)
    : m_config(config), m_mask(prepared.mask), m_levels(levels),
      m_observers(std::move(prepared.observers)) {
  if (config.HasGridFields())
    m_fields = std::make_unique<FieldPlan>(config);
  if (config.HasProbes())
    m_observers.push_back(std::make_unique<ProbeObserver>(
        config, prepared, protect_files, m_probe_segments, m_final_points));
#if LBM_ENABLE_TEST_HOOKS
  if (m_config.timing)
    profile::ReportDevice();
#endif
}

RunDiagnostics::~RunDiagnostics() = default;

void PreparedDiagnostics::Prepare(DiagnosticsConfig const& config,
                                  std::vector<PointLevel> const& levels,
                                  detail::RunWindow const* window,
                                  int checkpoint_interval) {
  // Each path and interpolation mode binds a distinct support plan.
  // All ranks visit these in first-use order, including empty owners.
  using Key = std::pair<std::string_view, bool>;
  namespace pd = amrex::ParallelDescriptor;
  std::map<Key, std::size_t> inputs;
  probes.report_storage = config.report_storage;
  probes.groups.reserve(config.probe_groups.size());
  ProbeBatch* owner = nullptr;
  for (auto const& group : config.probe_groups) {
    auto [it, inserted] = inputs.try_emplace(Key{group.input, group.linear},
                                             probes.inputs.size());
    if (inserted) {
      auto const other = inputs.find(Key{group.input, !group.linear});
      PointLocations located;
      if (other != inputs.end())
        located = probes.inputs[other->second].all;
      probes.inputs.push_back(ReadProbeGroup(group.input, group.name, levels,
                                             mask, group.linear, located));
      auto& plan = probes.inputs.back();
      if (!located)
        probes.location_bytes =
            SampleStorage::Sum(probes.location_bytes, CapacityBytes(*plan.all));
      auto const supports = plan.SupportCount();
      AMREX_ALWAYS_ASSERT(plan.all->size() <= PointBuffers::max_points &&
                          supports <= PointBuffers::max_supports);
      plan.probe_linear = group.linear;
      // All ranks, including empty owners, must drain the same slot count.
      auto& shape = plan.probe_shape;
      shape = {int(plan.all->size()), int(supports)};
      pd::Bcast(shape.data(), 2, pd::IOProcessorNumber());
      AMREX_ALWAYS_ASSERT(shape[0] > 0 && shape[1] > 0 &&
                          plan.local.size() <= std::size_t(shape[1]));
    }
    auto const [points, supports] = probes.inputs[it->second].probe_shape;
    auto& batch = probes.groups.emplace_back(it->second, group.interval_steps,
                                             group.linear ? supports : points,
                                             group.fields);
    // Only completed steps in (start, end] can enqueue a sample. Periodic
    // checkpoints drain every group after sampling, even across a restart.
    if (window) {
      int const every = group.interval_steps;
      int const samples = window->stop.end / every - window->start / every;
      batch.reserved_steps = std::min(batch.buffer_steps, samples);
      if (checkpoint_interval > 0)
        batch.reserved_steps = std::min(batch.reserved_steps,
                                        1 + (checkpoint_interval - 1) / every);
    }
    if (!owner || !owner->Include(batch))
      owner = &batch;
    if (config.report_storage && pd::IOProcessor()) {
      // Consecutive groups share the root drain, so these are not additive.
      amrex::Print() << "PROBE_CAPACITY group=" << group.name
                     << " supports=" << supports
                     << " slots=" << batch.reserved_steps << " receive_bytes="
                     << batch.Elements(supports) * sizeof(amrex::Real) << "\n";
    }
  }
  if (config.sample_points_linear &&
      !inputs.contains(Key{config.sample_points_input, true}))
    ValidateLinearSamplePoints(config.sample_points_input, levels, mask);
}

SampleStorage PreparedDiagnostics::ProbePlans::PlannedStorage() const {
  namespace pd = amrex::ParallelDescriptor;
  SampleStorage bytes{location_bytes};
  for (auto const& plan : inputs) {
    // The fallback read layout remains live even if a surface can lend slots.
    auto const slots = plan.frame ? plan.frame->slots.size() : 0;
    bytes.Add(
        {CapacityBytes(plan.stencils, plan.rows, plan.owner_counts), 0,
         SampleStorage::VectorBytes(plan.local.size(), sizeof(amrex::Long))});
    bytes.Add({0, 0, SampleStorage::VectorBytes(slots, sizeof(int))});
  }
  // Independent batches overlap on device. Sequential drains reuse the
  // same local download and root gather storage, even at different widths.
  SampleStorage drain;
  for (std::size_t i = 0; i < groups.size();) {
    auto const& batch = groups[i];
    auto const& plan = inputs[batch.input];
    auto const local = SampleStorage::VectorBytes(
        batch.Elements(plan.local.size()), sizeof(amrex::Real));
    auto const receive =
        pd::IOProcessor() && pd::NProcs() > 1
            ? batch.Elements(plan.probe_shape[1]) * sizeof(amrex::Real)
            : 0;
    drain.Peak({receive, local, 0});
    auto const schedule =
        batch.reserved_steps * sizeof(ProbeBatch::SampleEvent);
    auto const layout = pd::IOProcessor() && pd::NProcs() > 1
                            ? 2 * std::size_t(pd::NProcs()) * sizeof(int)
                            : 0;
    bytes.Add({SampleStorage::Sum(schedule, layout), 0, local});
    i += batch.output_count;
  }
  bytes.Add(drain);
  return bytes;
}

void RunDiagnostics::InitializeObservers() {
  AMREX_ALWAYS_ASSERT(!m_levels.empty());
  for (auto& observer : m_observers)
    observer->Initialize(m_levels);
}

bool RunDiagnostics::ObserveStep(int step, int levels) {
  RecordTiming(step, levels);
  for (auto& observer : m_observers)
    observer->AfterStep(m_levels);
  return detail::FirstOrInterval(step, m_config.metrics_interval);
}

void RunDiagnostics::FinishObservers() {
  for (auto& observer : m_observers)
    observer->Finish(m_levels);
  m_observers.clear();
}

void RunDiagnostics::EnsureCompositeSampler(
    FixedHierarchyDriver const& hierarchy) {
  if (m_composite_sampler) {
    return;
  }
  m_composite_sampler = std::make_unique<CompositeStateSampler>(hierarchy);
}

void RunDiagnostics::RecordTiming(int step, int levels) {
#if LBM_ENABLE_TEST_HOOKS
  if (m_config.timing && step == DiagnosticsConfig::timing_warmup_steps) {
    amrex::Gpu::streamSynchronizeAll();
    if (m_config.mpi_profile)
      profile::Begin(levels);
    amrex::ParallelDescriptor::Barrier();
    amrex::Print() << "LBM_TIMING_START step="
                   << DiagnosticsConfig::timing_warmup_steps << std::endl;
    amrex::ParallelDescriptor::Barrier();
    m_measured_start = amrex::second();
  } else if (m_config.timing && step == DiagnosticsConfig::timing_end_step) {
    amrex::Gpu::streamSynchronizeAll();
    double elapsed = amrex::second() - m_measured_start;
    double const local_elapsed = elapsed;
    amrex::ParallelDescriptor::ReduceRealMax(elapsed);
    if (m_config.mpi_profile)
      profile::Finish(local_elapsed);
    amrex::Print() << (levels > 1 ? "LBM_REFINED_TIMING"
                                  : "LBM_SINGLE_LEVEL_TIMING")
                   << " steps=" << DiagnosticsConfig::timing_measured_steps
                   << " elapsed_max_s=" << elapsed << " sec_per_step="
                   << elapsed / DiagnosticsConfig::timing_measured_steps
                   << '\n';
    m_timing_completed = true;
  }
#else
  (void)step;
  (void)levels;
#endif
}

void RunDiagnostics::RequireCompletedTiming(int step) const {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !m_config.timing || m_timing_completed,
      "lbm3d.timing requires " +
          std::to_string(DiagnosticsConfig::timing_warmup_steps) +
          " warmup and " +
          std::to_string(DiagnosticsConfig::timing_measured_steps) +
          " measured steps; run ended at step " + std::to_string(step) +
          ". Increase max_step or stop_time.");
}

double RunDiagnostics::LatticeMass(LBM3D const& base,
                                   FixedHierarchyDriver const* hierarchy) {
  if (hierarchy)
    return CurrentMoments(*hierarchy).mass;
  return Sampled(base.Step()) ? m_single_mass : base.TotalMass();
}

CompositeMoments const&
RunDiagnostics::CurrentMoments(FixedHierarchyDriver const& hierarchy) {
  int const step = hierarchy.Level(0).Step();
  if (m_moments_step != step) {
    EnsureCompositeSampler(hierarchy);
    m_moments = CheckedCompositeMoments(*m_composite_sampler);
    m_moments_step = step;
  }
  return m_moments;
}

void RunDiagnostics::AfterStep(LBM3D const& solver) {
  if (ObserveStep(solver.Step(), 1))
    PrintSingleMetrics(solver);
}

std::optional<double>
RunDiagnostics::AfterStep(FixedHierarchyDriver const& hierarchy) {
  if (ObserveStep(hierarchy.Level(0).Step(), hierarchy.LevelCount()))
    return PrintCompositeMetrics(hierarchy);
  return std::nullopt;
}

void RunDiagnostics::FinishFields(std::vector<amrex::BoxArray> const& covered) {
  if (m_fields && !SeriesEnabled()) {
    m_fields->Write(m_levels, covered, m_mask, -1);
    m_grid_storage = m_fields->Storage(m_config.report_storage);
    m_fields.reset();
  }
  if (!m_config.sample_points_input.empty())
    WriteSamplePoints(
        m_levels, m_config.sample_points_input, m_config.sample_points_output,
        m_mask, m_final_points.lock().get(), m_config.sample_points_linear);
}

int RunDiagnostics::WriteFrame(std::vector<amrex::BoxArray> const& covered) {
  int step = m_levels.front()->Step();
  AMREX_ALWAYS_ASSERT(SeriesEnabled() && step > m_last_frame);
  if (m_first_frame < 0)
    m_first_frame = step;
  if (m_fields) {
    m_fields->Write(m_levels, covered, m_mask, m_first_frame);
    if (step == m_first_frame)
      m_grid_storage = m_fields->Storage(m_config.report_storage);
  }
  m_last_frame = step;
  amrex::Print() << std::setprecision(17) << "LBM_SERIES coarse_step=" << step
                 << " time=" << m_levels.front()->Time() << '\n';
  return m_first_frame;
}

void RunDiagnostics::ValidateCheckpoint(
    std::vector<LBM3D const*> const& levels) {
  // Unlike composite metrics, checkpoints include covered parent cells.
  // The archive still checks raw AA storage independently on every write.
  bool const single = levels.size() == 1 && m_levels.size() == 1 &&
                      levels.front() == m_levels.front();
  if (single && m_validated_step == levels.front()->Step())
    return;
  auto const result = detail::CheckPhysicalStates(levels);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      result.Valid(), "Refusing to checkpoint invalid AA populations.");
  if (single)
    m_validated_step = levels.front()->Step();
}

std::string RunDiagnostics::PrepareCheckpoint() {
  for (auto& observer : m_observers)
    observer->BeforeCheckpoint(m_levels);
  return std::move(m_probe_segments);
}

void RunDiagnostics::PublishFrames() {
  if (!SeriesEnabled())
    return;
  AMREX_ALWAYS_ASSERT(m_last_frame >= 0);
  if (m_fields) {
    m_fields->Publish();
    m_fields.reset();
  }
}

void RunDiagnostics::Finish(LBM3D const& solver) {
  if (m_config.metrics_interval == 0) {
    if (m_validated_step != solver.Step() || &solver != m_levels.front())
      ValidateFinalState(solver);
  } else if (!Sampled(solver.Step())) {
    PrintSingleMetrics(solver);
  }
  RequireCompletedTiming(solver.Step());
  if (m_config.field_summary) {
    PrintStateSummary(solver);
  }
  FinishFields({});
#if LBM_ENABLE_TEST_HOOKS
  if (std::getenv("LBM_FIELD_FIFO") != nullptr) {
    StreamStateToFifo(solver);
  }
#endif
  FinishObservers();
}

double RunDiagnostics::Finish(FixedHierarchyDriver const& hierarchy) {
  int const step = hierarchy.Level(0).Step();
  double const mass = Sampled(step) ? CurrentMoments(hierarchy).mass
                                    : PrintCompositeMetrics(hierarchy);
  RequireCompletedTiming(step);
  FinishFields(hierarchy.CoveredRegions());
  FinishObservers();
  return mass;
}

void RunDiagnostics::PrintSingleMetrics(LBM3D const& solver) {
  m_single_mass = PrintStateMetrics(solver);
  m_last_metrics_step = solver.Step();
  // Single-level metrics validate every physical population and moment.
  // Composite metrics skip covered parent cells and cannot do this.
  if (m_levels.size() == 1 && m_levels.front() == &solver)
    m_validated_step = solver.Step();
}

double
RunDiagnostics::PrintCompositeMetrics(FixedHierarchyDriver const& hierarchy) {
  auto const& moments = CurrentMoments(hierarchy);
  int const step = hierarchy.Level(0).Step();
  amrex::Print() << std::setprecision(17)
                 << "LBM_COMPOSITE_METRICS step=" << step
                 << " levels=" << hierarchy.LevelCount()
                 << " mass=" << moments.mass
                 << " momentum=" << moments.momentum[0] << ','
                 << moments.momentum[1] << ',' << moments.momentum[2]
                 << " kinetic=" << moments.kinetic_energy << '\n';
  amrex::Print() << std::setprecision(17)
                 << "LBM_COMPOSITE_EXTREMA step=" << step
                 << " min_rho=" << moments.min_rho << " min_f=" << moments.min_f
                 << " max_ma=" << moments.max_ma << '\n';
  PrintMachPeak(step, moments.max_ma, moments.peak);
  m_last_metrics_step = step;
  return moments.mass;
}

} // namespace lbm3d
