#ifndef LBM3D_TESTS_WALL_ENERGY_H_
#define LBM3D_TESTS_WALL_ENERGY_H_
#include "WallReadback.H"
#include <WallStepView.H>
#include <map>
#include <sstream>

namespace lbm3d::tests::wall {
// Stationary, unforced, independent D48 facets. Store energy increments
// (not powers). Positive signs always denote energy gained by the fluid.
class WallEnergy {
  using Sampler = ibm::CurvedWallSampler;
  struct State {
    double mass = 0.;
    Point momentum{};
    void Deposit(int q, double dm) {
      mass += dm;
      momentum = Add(momentum, Direction(q), dm);
    }
    double Kinetic() const {
      AMREX_ALWAYS_ASSERT(mass > 0. && std::isfinite(mass));
      return .5 * Dot(momentum, momentum) / mass;
    }
    Point Velocity() const { return Add({}, momentum, 1. / mass); }
  };
  // Exact identity for unequal endpoint masses. Direct transport can move
  // mass between receivers, even though a response group conserves mass.
  static double Work(State const& a, State const& b) {
    auto const u = a.Velocity(), v = b.Velocity();
    return .5 * (Dot(Add(u, v), Add(b.momentum, a.momentum, -1.)) -
                 Dot(u, v) * (b.mass - a.mass));
  }
  struct Member {
    int sample, group;
  };
  struct Deposit {
    int column, group;
    double volume;
  };
  struct Segment {
    int receiver, q, begin, end;
  };
  std::vector<Member> m_members;
  std::vector<Sampler::Row> m_rows;
  std::vector<Sampler::Link> m_links;
  std::vector<Segment> m_segments;
  std::vector<Deposit> m_terms;
  std::vector<State> m_direct;
  std::vector<double> m_old;
  double m_volume;
  int m_next = 0, m_start = 0;
  bool m_pending = false, m_initialized = false;
  enum Field {
    Facets,
    Limited,
    Target,
    Reflection,
    Request,
    Applied,
    Withheld,
    AppliedPositive,
    AppliedNegative,
    WithheldAbs,
    Receivers,
    Old,
    Base,
    Corrected,
    Decoded,
    Direct,
    Spin,
    Gain,
    Loss,
    SpinGain,
    SpinLoss,
    DirectWork,
    SpinWork,
    Round,
    RoundAbs,
    MassChange,
    Count
  };
  static constexpr int batch = 8;
  std::array<double, batch * Count> m_values{};
  std::array<double, batch> m_error{};

public:
  WallEnergy(std::vector<case_io::EbBlock> const& blocks,
             std::vector<Cell> const& roots, double volume)
      : m_volume(volume) {
    std::map<Cell, int> samples, groups;
    for (int id = 0; id < int(roots.size()); ++id)
      groups.emplace(roots[id], id);
    for (auto const& block : blocks)
      for (auto const& s : block.stencils)
        AMREX_ALWAYS_ASSERT(
            samples.emplace(s.facet, int(samples.size())).second);
    for (auto const& block : blocks)
      for (auto const& g : block.responses) {
        AMREX_ALWAYS_ASSERT(g.members.size() == 1 && g.inverse.empty());
        auto const& cell = g.members.front().facet;
        m_members.push_back({samples.at(cell), groups.at(cell)});
      }
    AMREX_ALWAYS_ASSERT(samples.size() == m_members.size());
  }
  // Once per layout. Self links deposit mass in direction -q. Neighbor
  // torque transfers are already present in CorrectedMass on its owner.
  void Bind(ibm::WallStepView const& view,
            std::vector<case_io::WallSpin> const& spin, int n,
            std::map<std::pair<Cell, int>, int> const& columns,
            std::vector<int> const& groups) {
    AMREX_ALWAYS_ASSERT(view.sampler && view.feedback);
    m_rows = Read(view.sampler->SampleRows());
    m_links = Read(view.sampler->SampleLinks());
    AMREX_ALWAYS_ASSERT(m_rows.size() == m_members.size());
    std::map<Cell, int> receivers;
    for (auto const& cell : view.feedback->Receivers())
      receivers.emplace(cell, int(receivers.size()));
    m_old.resize(receivers.size());
    m_direct.resize(receivers.size());
    for (auto const& row : spin) {
      AMREX_ALWAYS_ASSERT(row.returns.empty());
      int const id = receivers.at(row.center);
      int previous = -1;
      for (auto const& dep : row.deposits) {
        AMREX_ALWAYS_ASSERT(dep.code > 0);
        if (previous != dep.q) {
          previous = dep.q;
          int const offset = int(m_terms.size());
          m_segments.push_back({id, d3q19::opposite[dep.q], offset, offset});
        }
        int const col = columns.at(
            {case_io::WallFacetCell(row.center, n, dep.code), dep.q});
        m_terms.push_back({col, groups.at(col), dep.volume});
        ++m_segments.back().end;
      }
    }
  }
  void Prepare(int step, ibm::WallStepView const& view,
               std::vector<double> const& rhs, std::vector<double> const& final,
               std::vector<double> const& changes) {
    AMREX_ALWAYS_ASSERT(m_initialized && step == m_next && !m_pending);
    m_pending = true;
    auto* v = m_values.data() + (step - m_start) * Count;
    auto const macros = Read(view.sampler->SampleValues());
    auto const targets = Read(view.targets);
    for (std::size_t i = 0; i < m_members.size(); ++i) {
      auto const member = m_members[i];
      auto const& row = m_rows[member.sample];
      auto const& t = targets[member.sample];
      Point u{};
      double rho = 0.;
      for (int k = row.begin; k < row.end; ++k) {
        auto const link = m_links[k];
        auto const& value = macros[link.slot];
        rho += link.weight * value.rho;
        u = Add(u, value.velocity, link.weight);
      }
      u = Tangent(u, row.normal);
      // One lattice impulse is multiplied by h^3 = h^2 dt. RHS is
      // already a physical impulse. Both use the same old-state slip.
      double const goal = m_volume * Dot(t.impulse, u);
      double const reference = -m_volume * row.area * t.stress * Norm(u);
      AMREX_ALWAYS_ASSERT(goal <= 0. && std::abs(goal - reference) < 1.e-14 &&
                          std::abs(t.rho - rho) < 1.e-11);
      double const alpha = final[member.group];
      Point const residual{rhs[3 * i], rhs[3 * i + 1], rhs[3 * i + 2]};
      double const request = Dot(residual, u);
      double const reflection =
          Dot(Add(Add({}, t.impulse, m_volume), residual, -1.), u);
      double const applied = reflection + alpha * request;
      double const withheld = (1. - alpha) * request;
      v[Facets]++;
      v[Limited] += alpha < 1.;
      v[Target] += goal;
      v[Reflection] += reflection;
      v[Request] += request;
      v[Applied] += applied;
      v[Withheld] += withheld;
      v[WithheldAbs] += std::abs(withheld);
      v[AppliedPositive] += std::max(applied, 0.);
      v[AppliedNegative] += std::min(applied, 0.);
    }
    std::fill(m_direct.begin(), m_direct.end(), State{});
    for (auto const& s : m_segments) {
      double mass = 0.;
      for (int j = s.begin; j < s.end; ++j) {
        auto const& term = m_terms[j];
        mass += term.volume * (changes[term.column] * final[term.group]);
      }
      m_direct[s.receiver].Deposit(s.q, mass);
    }
  }
  void Observe(int completed, ibm::WallFeedback const& fb,
               WallReadback const& reader,
               std::vector<double> const& observed) {
    bool const initial = completed == 0;
    AMREX_ALWAYS_ASSERT(initial ? !m_initialized
                                : m_pending && completed == m_next + 1);
    auto const base = initial ? std::vector<double>{} : Read(fb.BaseMass());
    auto const& corrected = reader.Corrected();
    int const offset = m_next - m_start;
    auto* v = m_values.data() + offset * Count;
    AMREX_ALWAYS_ASSERT(observed.size() == 19 * m_old.size() &&
                        (initial || (base.size() == observed.size() &&
                                     corrected.size() == observed.size())));
    for (std::size_t i = 0; i < m_old.size(); ++i) {
      State a, c, d;
      for (int q = 0; q < 19; ++q) {
        auto const k = i * 19 + q;
        d.Deposit(q, observed[k] * reader.Volume(i));
        if (!initial) {
          a.Deposit(q, base[k]);
          c.Deposit(q, corrected[k]);
        }
      }
      if (!initial) {
        State const b{a.mass + m_direct[i].mass,
                      Add(a.momentum, m_direct[i].momentum)};
        double const direct = b.Kinetic() - a.Kinetic();
        double const spin = c.Kinetic() - b.Kinetic();
        double const delta = c.Kinetic() - a.Kinetic();
        double const rounding = d.Kinetic() - c.Kinetic();
        double const first = Work(a, b), second = Work(b, c);
        double const error = std::max(
            {std::abs(direct - first), std::abs(spin - second),
             std::abs(rounding - Work(c, d)), std::abs(c.mass - b.mass)});
        AMREX_ALWAYS_ASSERT(std::isfinite(error) && error < 1.e-14);
        m_error[offset] = std::max(m_error[offset], error);
        v[Receivers]++;
        v[Old] += m_old[i];
        v[Base] += a.Kinetic();
        v[Corrected] += c.Kinetic();
        v[Decoded] += d.Kinetic();
        v[Direct] += direct;
        v[Spin] += spin;
        v[DirectWork] += first;
        v[SpinWork] += second;
        v[Gain] += std::max(delta, 0.);
        v[Loss] += std::min(delta, 0.);
        v[SpinGain] += std::max(spin, 0.);
        v[SpinLoss] += std::min(spin, 0.);
        v[Round] += rounding;
        v[RoundAbs] += std::abs(rounding);
        v[MassChange] += c.mass - a.mass;
      }
      m_old[i] = d.Kinetic();
    }
    m_initialized = true;
    if (!initial) {
      m_pending = false;
      if (++m_next - m_start == batch)
        Flush();
    }
  }
  void Flush() {
    namespace mpi = amrex::ParallelDescriptor;
    AMREX_ALWAYS_ASSERT(!m_pending);
    int const n = m_next - m_start;
    if (!n)
      return;
    mpi::ReduceRealSum(m_values.data(), n * Count, mpi::IOProcessorNumber());
    mpi::ReduceRealMax(m_error.data(), n, mpi::IOProcessorNumber());
    if (mpi::IOProcessor()) {
      constexpr char const* fields[] = {
          "facets",       "limited",     "target",
          "reflection",   "request",     "applied",
          "withheld",     "applied_pos", "applied_neg",
          "withheld_abs", "receivers",   "old",
          "base",         "corrected",   "decoded",
          "direct",       "spin",        "gain",
          "loss",         "spin_gain",   "spin_loss",
          "direct_work",  "spin_work",   "round",
          "round_abs",    "dm"};
      static_assert(sizeof(fields) / sizeof(*fields) == Count);
      for (int s = 0; s < n; ++s) {
        std::ostringstream line;
        line << std::setprecision(17) << "WALL_ENERGY fine=" << m_start + s + 1;
        for (int j = 0; j < Count; ++j)
          line << ' ' << fields[j] << '=' << m_values[s * Count + j];
        amrex::Print() << line.str() << " max_error=" << std::setprecision(17)
                       << m_error[s] << '\n';
      }
    }
    m_values.fill(0.);
    m_error.fill(0.);
    m_start = m_next;
  }
};
} // namespace lbm3d::tests::wall
#endif
