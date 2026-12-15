#ifndef LBM3D_WALL_FEEDBACK_H_
#define LBM3D_WALL_FEEDBACK_H_
#include "WallSpinGuard.H"
#include "WallIncidentPlan.H"
#include "WallResponsePlan.H"
#include "ReflectedTargetWriter.H"
#include "SurfelGrid.H"
#include <SurfelData.H>
#include <AMReX_Reduce.H>
#include <algorithm>
#if LBM_ENABLE_TEST_HOOKS
#include <limits>
#include <optional>
#endif
namespace lbm3d::ibm {

// Every lane reads the same direction in the reaction loop. Keep the
// lattice in constant memory so the loop need not keep nine pairs live.
namespace detail {
inline AMREX_GPU_CONSTANT auto const reaction_cx = d3q19::cx;
inline AMREX_GPU_CONSTANT auto const reaction_cy = d3q19::cy;
inline AMREX_GPU_CONSTANT auto const reaction_cz = d3q19::cz;
} // namespace detail

// Odd-step target rows are owned by the physical destination. Always assemble
// there so both guard passes see a complete FP64 mass vector, even when the
// actual even-step AA slot belongs to the predecessor on another rank.
class WallFeedback : private WallGather {
  using Cell = case_io::CellIndex;
  using Point = case_io::Point3;
  WallSpinGuard m_guard;
  WallIncidentPlan m_incident;
  WallResponsePlan m_response;
  Gather m_even;
  Device<int> m_indices;
  Device<double> m_physical, m_base;
  Device<Point> m_arm;

public:
  // CUDA extended lambdas require a public record type.
  struct GroupSpan {
    int first, end, factor;
  };

private:
  Device<GroupSpan> m_groups;
#if LBM_ENABLE_TEST_HOOKS
  // Reuse AMReX's per-block partials across all fine steps of one parity.
  // Reading value() inside the loop would synchronize on every substep.
  struct Phase {
    amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum,
                     amrex::ReduceOpMin, amrex::ReduceOpMin>
        ops;
    amrex::ReduceData<amrex::Long, double, double, double, int> data{ops};
    amrex::Long steps = 0;
  };
  std::optional<Phase> m_phase[2];
  int m_completed = -1;
#endif

public:
  WallFeedback(std::vector<case_io::EbBlock> const& blocks, int n,
               amrex::BoxArray const& boxes,
               amrex::DistributionMapping const& mapping,
               amrex::Geometry const& geometry,
               std::vector<SurfelBoxData> const& fluid, Point const& center)
      : m_guard(blocks, n, boxes, mapping),
        m_incident(blocks, n, boxes, mapping,
                   geometry.CellSize(0) * geometry.CellSize(1) *
                       geometry.CellSize(2)),
        m_response(blocks, n, boxes, mapping, m_guard.Columns()) {
    std::map<Cell, Point> centroids;
    for (auto const& block : fluid)
      for (auto const& f : block.fluid_cells)
        if (f.volume > 0.)
          centroids.emplace(f.cell, f.centroid);
    std::vector<Point> arms;
    for (auto const& cell : Receivers()) {
      auto const it = centroids.find(cell);
      Point arm{};
      for (int d = 0; d < 3; ++d) {
        double const position =
            it == centroids.end()
                ? geometry.ProbLo(d) +
                      (cell[d] - geometry.Domain().smallEnd(d) + .5) *
                          geometry.CellSize(d)
                : it->second[d];
        arm[d] = position - center[d];
      }
      arms.push_back(arm);
    }
    Upload(arms, m_arm);
    // The root owns the RHS of every member, including remote facets.
    // Match it once to the shared final factor. Never count replicas.
    std::map<Cell, int> factors;
    for (auto const& root : m_guard.Groups())
      factors.emplace(root, Count(factors.size()));
    std::vector<GroupSpan> spans;
    std::size_t offset = 0;
    for (auto const& block : blocks)
      for (auto const& group : block.responses) {
        int const first = Count(offset);
        offset += 3 * group.members.size();
        spans.push_back(
            {first, Count(offset), factors.at(group.members.front().facet)});
      }
    AMREX_ALWAYS_ASSERT(offset == m_response.OrderedResidual().size());
    Upload(spans, m_groups);
  }
  std::vector<Cell> const& Receivers() const { return m_guard.Receivers(); }
  void Bind(std::vector<Key> const& physical, std::vector<Key> const& even,
            DistributionFab const& state, ReflectedPopulationGpu& transport) {
    transport.EnableWallTrace();
    m_incident.Bind(transport.Sources(), m_guard.Rows());
    std::map<Key, int> local;
    for (auto const& key : physical) {
      auto const inserted = local.emplace(key, Count(local.size()));
      AMREX_ALWAYS_ASSERT(inserted.second);
    }
    std::vector<int> indices;
    for (auto const& cell : Receivers())
      for (int q = 0; q < 19; ++q) {
        auto const it = local.find({cell[0], cell[1], cell[2], q});
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            it != local.end(),
            "Missing EB2 force-couple predecessor. Extend the finest region.");
        indices.push_back(it->second);
      }
    Count(indices.size());
    Upload(indices, m_indices);
    m_base.resize(indices.size());
    m_physical.resize(physical.size());
    std::vector<std::pair<Key, int>> requests;
    for (auto const& key : even)
      requests.emplace_back(key, detail::OwnerOfCell({key[0], key[1], key[2]},
                                                     state.boxArray(),
                                                     state.DistributionMap()));
    BuildGather(m_even, local, requests, 1);
    // Every physical address has exactly one even slot. Check the reverse
    // permutation on its owner, including slots requested from other ranks.
    std::vector<unsigned char> used(physical.size());
    auto mark = [&](int id) {
      AMREX_ALWAYS_ASSERT(used.at(id) == 0);
      used[id] = 1;
    };
    for (auto const& [key, rank] : requests)
      if (rank == amrex::ParallelDescriptor::MyProc())
        mark(local.at(key));
    for (int id : m_even.send.groups)
      mark(id);
    AMREX_ALWAYS_ASSERT(std::find(used.begin(), used.end(), 0) == used.end());
  }
  // The reaction is the negative of the actual limited fluid increment,
  // with the force couples applied at fluid centroids, not at box centers.
  void Reaction(double const* corrected, Point& impulse, Point& torque) const {
    if (m_arm.empty())
      return;
    auto const* arms = m_arm.data();
    auto const* base = m_base.data();
    amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum,
                     amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum>
        ops;
    amrex::ReduceData<double, double, double, double, double, double> data(ops);
    using Values =
        amrex::GpuTuple<double, double, double, double, double, double>;
    ops.eval(Count(m_arm.size()), data,
             [=] AMREX_GPU_DEVICE(int i) noexcept -> Values {
               auto const r = arms[i];
               Point force{};
#pragma unroll 1
               for (int q = 1; q < 19; q += 2) {
                 int const k = 19 * i + q;
                 double const mass = (base[k] - corrected[k]) -
                                     (base[k + 1] - corrected[k + 1]);
                 force[0] += detail::reaction_cx[q] * mass;
                 force[1] += detail::reaction_cy[q] * mass;
                 force[2] += detail::reaction_cz[q] * mass;
               }
               return {force[0],
                       force[1],
                       force[2],
                       r[1] * force[2] - r[2] * force[1],
                       r[2] * force[0] - r[0] * force[2],
                       r[0] * force[1] - r[1] * force[0]};
             });
    auto const v = data.value();
    impulse[0] += amrex::get<0>(v);
    impulse[1] += amrex::get<1>(v);
    impulse[2] += amrex::get<2>(v);
    torque[0] += amrex::get<3>(v);
    torque[1] += amrex::get<4>(v);
    torque[2] += amrex::get<5>(v);
  }
#if LBM_ENABLE_TEST_HOOKS
  void BeginWindow(int fine_step) {
    AMREX_ALWAYS_ASSERT(m_completed < 0 && fine_step >= 0);
    m_completed = fine_step;
  }
  void RecordAppliedStep(bool old_step_even) {
    if (m_completed < 0)
      return;
    AMREX_ALWAYS_ASSERT(old_step_even == (m_completed % 2 == 0));
    auto& slot = m_phase[m_completed % 2];
    int const old_step = m_completed++;
    if (!slot)
      slot.emplace();
    ++slot->steps;
    if (m_groups.empty())
      return;
    auto const* spans = m_groups.data();
    auto const* rhs = m_response.OrderedResidual().data();
    auto const* factors = m_guard.FinalFactors().data();
    // Each group span resides on its response root, including when the
    // corresponding columns or torque centers are replicated remotely.
    slot->ops.eval(
        Count(m_groups.size()), slot->data,
        [=] AMREX_GPU_DEVICE(int i) noexcept
            -> amrex::GpuTuple<amrex::Long, double, double, double, int> {
          auto const span = spans[i];
          double const factor = factors[span.factor];
          double const requested = Requested(span, rhs);
          bool const limited = factor < 1.;
          return {limited ? 1L : 0L, requested, (1. - factor) * requested,
                  factor > 0. && factor <= 1. ? factor : -1.,
                  limited ? old_step : std::numeric_limits<int>::max()};
        });
  }
  std::array<WallLimitTotals, 2> TakeWindow() {
    std::array<WallLimitTotals, 2> result{};
    for (int i = 0; i < 2; ++i) {
      auto& slot = m_phase[i];
      if (!slot)
        continue;
      auto& total = result[i];
      total.steps = slot->steps;
      total.groups = total.steps * amrex::Long(m_groups.size());
      if (!m_groups.empty()) {
        auto const sums = slot->data.value();
        total.limited = amrex::get<0>(sums);
        total.requested = amrex::get<1>(sums);
        total.withheld = amrex::get<2>(sums);
        total.minimum = amrex::get<3>(sums);
        if (total.limited)
          total.first_limited = amrex::Long(amrex::get<4>(sums)) + 1;
      }
      slot.reset();
    }
    return result;
  }
  auto const& Guard() const { return m_guard; }
  auto const& BaseMass() const { return m_base; }
  auto const& Arms() const { return m_arm; }
#endif
  AMREX_GPU_DEVICE static double Requested(GroupSpan span,
                                           double const* rhs) noexcept {
    double requested = 0.;
    for (int j = span.first; j < span.end; j += 3)
      requested += ::sqrt(rhs[j] * rhs[j] + rhs[j + 1] * rhs[j + 1] +
                          rhs[j + 2] * rhs[j + 2]);
    return requested;
  }
  // Sample only when a load report is requested. Since the coupled
  // response is linear and each group uses one factor, the unfulfilled
  // correction is (1-factor) times the original tangential RHS.
  std::array<double, 4> LocalLimitSummary() const {
    if (m_groups.empty())
      return {};
    auto const* spans = m_groups.data();
    auto const* rhs = m_response.OrderedResidual().data();
    auto const* factors = m_guard.FinalFactors().data();
    amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpSum, amrex::ReduceOpSum>
        ops;
    amrex::ReduceData<double, double, double> data(ops);
    ops.eval(Count(m_groups.size()), data,
             [=] AMREX_GPU_DEVICE(
                 int i) noexcept -> amrex::GpuTuple<double, double, double> {
               auto const span = spans[i];
               double const factor = factors[span.factor];
               double const requested = Requested(span, rhs);
               return {factor < 1. ? 1. : 0., requested,
                       (1. - factor) * requested};
             });
    auto const sums = data.value();
    return {double(m_groups.size()), amrex::get<0>(sums), amrex::get<1>(sums),
            amrex::get<2>(sums)};
  }
  void Prepare(WallStepView const& view, ReflectedTargetWriter const& writer,
               bool even, bool loads, Point& impulse, Point& torque) {
    writer.Assemble(m_physical);
    auto const* ids = m_indices.data();
    auto* masses = m_physical.data();
    auto* base = m_base.data();
    int const count = Count(m_base.size());
    amrex::ParallelFor(count, [=] AMREX_GPU_DEVICE(int k) noexcept {
      base[k] = masses[ids[k]];
    });
    auto const& changes = m_response.Apply(m_incident.Residual(view));
    auto const& corrected =
        m_guard.Correct(m_incident.Available(view), changes, m_base);
    if (loads)
      Reaction(corrected.data(), impulse, torque);
    auto const* values = corrected.data();
    amrex::ParallelFor(count, [=] AMREX_GPU_DEVICE(int k) noexcept {
      masses[ids[k]] = values[k];
    });
    if (even)
      Fetch<1>(m_even, masses);
  }
  Device<double> const& Masses(bool even) const {
    return even ? m_even.output : m_physical;
  }
};
} // namespace lbm3d::ibm
#endif
