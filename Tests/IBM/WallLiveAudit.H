#ifndef LBM3D_WALL_LIVE_AUDIT_H_
#define LBM3D_WALL_LIVE_AUDIT_H_
#include "WallSensitivity.H"
#include "WallLimitBands.H"
#include "WallEnergy.H"
#include <WallIncidentPlan.H>
#include <WallResponsePlan.H>
#include <WallReturnGuard.H>
#include <AMReX_Print.H>
#include <cstring>
#include <optional>
#include <iomanip>

namespace lbm3d::tests {
// Independent checks before and after limiting. In serial, sum the actual
// contact impulses including all earlier returns, without using the inverse.
// In MPI, hash by source and deposit so replicated columns are counted once.
class WallLiveAudit {
  using Cell = case_io::CellIndex;
  using Key = std::pair<Cell, int>;
  using Point = case_io::Point3;
  ibm::WallReturnGuard m_guard;
  ibm::WallIncidentPlan m_incident;
  ibm::WallResponsePlan m_plan;
  std::optional<ibm::WallStepView> m_view;
  std::map<Key, int> m_column, m_source;
  std::vector<case_io::WallSpin> m_spin;
  std::vector<wall::Facet> m_facets;
  std::vector<std::pair<Cell, case_io::EbWallGuard>> m_rows;
  std::optional<wall::ReflectionAudit> m_reflection;
  std::optional<WallReadback> m_readback;
  wall::Load m_before;
  bool m_loads;
  bool m_locate = false;
  std::optional<wall::WallReceiverTrace> m_trace;
  std::optional<wall::WallEnergy> m_energy;
  int m_n;
  double m_volume, m_dx, m_dt = 0.;
  Key Column(Cell const& source, int q, int code) const {
    return {case_io::WallFacetCell(source, m_n, std::abs(code)),
            code > 0 ? q : d3q19::opposite[q]};
  }
  static wall::Load Body(ibm::ReflectedTransportCorrection const& impl) {
    return {impl.AccumulatedLocalBodyImpulse(),
            impl.AccumulatedLocalBodyTorqueImpulse()};
  }
  // Use the solved columns only as input. Reference impulses come from
  // signed contacts and ordered return pairs, never the response inverse.
  double CheckBalance(int step, std::vector<double> const& changes,
                      std::vector<double> const& first,
                      ibm::ReflectedTransportCorrection const& impl) {
    using namespace wall;
    auto const trace = Read(m_view->transport.WallTrace());
    auto const targets = Read(m_view->targets);
    auto const* fb = m_view->feedback;
    auto const& groups = m_guard.ColumnGroups();
    auto const factors = fb ? Read(fb->Guard().FinalFactors())
                            : std::vector<double>(m_guard.Groups().size(), 1.);
    if (fb)
      AMREX_ALWAYS_ASSERT(fb->Guard().Columns() == m_guard.Columns() &&
                          fb->Guard().ColumnGroups() == groups);
    std::map<Cell, int> index;
    std::vector<Balance> balances(m_facets.size());
    std::vector<ContactReference> reference(study ? m_facets.size() : 0);
    std::vector<int> members(factors.size());
    std::vector<Point> closure(factors.size());
    std::map<Key, double> direct;
    for (std::size_t i = 0; i < m_facets.size(); ++i)
      AMREX_ALWAYS_ASSERT(index.emplace(m_facets[i].cell, int(i)).second);
    for (auto const& [key, column] : m_column) {
      auto& group = balances.at(index.at(key.first)).group;
      if (group < 0) {
        group = groups.at(column);
        ++members.at(group);
      }
      AMREX_ALWAYS_ASSERT(group == groups.at(column));
    }
    Load reaction;
    for (auto const& spin : m_spin) {
      for (auto const& d : spin.deposits) {
        auto const key = Column(spin.center, d.q, d.code);
        int const i = index.at(key.first);
        auto& b = balances[i];
        auto const k = 4L * m_source.at({spin.center, d.q});
        double incident =
            d.volume *
            (trace[k] - targets[i].rho * d3q19::weight_numerators[d.q] / 36.);
        for (int j = 0; j < 3; ++j)
          incident += trace[k + 1 + j] * d.offset[j];
        double const delta = changes.at(m_column.at(key));
        double const applied = delta * factors.at(b.group);
        auto const incoming = Direction(key.second);
        if (study)
          reference[i].Hit(incoming, d, &trace[k], targets[i].rho, delta);
        b.full.Hit(incoming, incident, d.volume * delta);
        b.applied.Hit(incoming, incident, d.volume * applied);
        if (fb) {
          // Reverse departure q gives outgoing -q. Include the subcell
          // first moment rather than evaluating torque at the cell center.
          auto const c = Direction(d.q);
          auto const first =
              Add(d.offset, m_readback->Arm(spin.center), d.volume);
          reaction.Accumulate(c, d.volume * applied, Add({}, first, applied));
          closure[b.group] = Add(closure[b.group], c, d.volume * applied);
          direct[{spin.center, d3q19::opposite[d.q]}] += d.volume * applied;
        }
      }
      for (auto const& p : spin.returns) {
        auto const early = Column(spin.center, p.q, p.earlier);
        auto const late = Column(spin.center, p.q, p.later);
        auto& a = balances.at(index.at(early.first));
        auto& b = balances.at(index.at(late.first));
        AMREX_ALWAYS_ASSERT(a.group == b.group);
        a.repeated = b.repeated = true;
        double const incident = p.volume * changes.at(m_column.at(early));
        if (study)
          reference[index.at(late.first)].Return(
              Direction(late.second), p.volume, changes.at(m_column.at(early)));
        b.full.Return(Direction(late.second), incident);
        b.applied.Return(Direction(late.second),
                         incident * factors.at(a.group));
      }
    }
    double error = 0.;
    ShearSummary shear;
    double peak = 0., area = 0., volume = 0.;
    double min_ratio = std::numeric_limits<double>::max();
    int failures = 0;
    for (std::size_t i = 0; i < m_facets.size(); ++i) {
      auto const& facet = m_facets[i];
      auto const& b = balances[i];
      auto const goal = Add({}, targets[i].impulse, m_volume);
      double const residual =
          Norm(Add(b.full.Delivered(facet.normal), goal, -1.)) / m_volume;
      AMREX_ALWAYS_ASSERT(std::isfinite(residual));
      error = std::max({error, residual, std::abs(b.full.mass) / m_volume,
                        std::abs(b.applied.mass) / m_volume});
      if (!fb)
        continue;
      auto const group = b.group;
      double const factor = factors.at(group);
      AMREX_ALWAYS_ASSERT(factor > 0. && factor <= 1.);
      shear.Record(facet, b, goal, factor, members[group] == 1, m_dx, m_dt);
      if (study) {
        study->Capture(i, b, factor, goal, facet.normal);
        double const a = facet.area * m_dx * m_dx;
        double const defect =
            reference[i].Error(facet.normal, goal) / (a * m_dt);
        AMREX_ALWAYS_ASSERT(std::isfinite(defect));
        if (defect >= 1.e-10) {
          ++failures;
          min_ratio = std::min(min_ratio, reference[i].volume / (a * m_dt));
        }
        if (defect > peak) {
          peak = defect;
          volume = reference[i].volume;
          area = a;
        }
      }
      // Pressure from later hits participates in momentum closure even
      // though only its tangential projection participates in shear.
      closure[group] =
          Add(closure[group], Add(b.applied.direct, b.applied.returns));
    }
    AMREX_ALWAYS_ASSERT(error < 1.e-10);
    if (!fb)
      return error;
    for (auto const& net : closure)
      AMREX_ALWAYS_ASSERT(Norm(net) / m_volume < 1.e-10);
    bool const balanced = shear.Print(step);
    if (study) {
      // Finish all eight observations on the same trajectory, then fail
      // before reporting success if any per-facet check failed.
      study->passed &= balanced && failures == 0;
      amrex::Print() << std::setprecision(17) << "WALL_REFERENCE step=" << step
                     << " peak=" << peak << " area=" << area
                     << " volume=" << volume << " failures=" << failures
                     << " min_ratio=" << (failures ? min_ratio : 0.) << "\n";
    } else
      AMREX_ALWAYS_ASSERT(balanced);
    auto const summary = fb->LocalLimitSummary();
    auto const limited = std::count_if(factors.begin(), factors.end(),
                                       [](double f) { return f < 1.; });
    ReturnReplay replay(factors.size());
    if (limited) {
      for (auto const& [source, row] : m_rows) {
        auto column = [&](int code) {
          return m_column.at(Column(source, row.q, code));
        };
        replay.CheckRow(row, trace.data() + 4L * m_source.at({source, row.q}),
                        column, groups, changes);
      }
    }
    replay.Report(step, first, factors);
    AMREX_ALWAYS_ASSERT(
        summary[0] == factors.size() && summary[1] == limited &&
        std::abs(shear.gap - shear.withheld) < 1.e-11 &&
        std::abs(shear.increment + shear.withheld - shear.requested) < 1.e-11 &&
        std::abs(summary[2] - shear.requested) <
            1.e-11 * (1. + shear.requested) &&
        std::abs(summary[3] - shear.withheld) < 1.e-11 * (1. + shear.withheld));
    auto const balance = m_readback->CheckMass(*fb, direct);
    Load gpu;
    fb->Reaction(fb->Guard().CorrectedMass().data(), gpu.impulse, gpu.torque);
    double const reaction_error =
        std::max(balance.Error(reaction, m_volume, m_dx),
                 gpu.Error(reaction, m_volume, m_dx));
    double load_error = 0.;
    Load total = m_reflection->Integrate(m_source, trace);
    total.impulse = Add(total.impulse, reaction.impulse);
    total.torque = Add(total.torque, reaction.torque);
    if (m_loads) {
      auto actual = Body(impl);
      actual.impulse = Add(actual.impulse, m_before.impulse, -1.);
      actual.torque = Add(actual.torque, m_before.torque, -1.);
      load_error = actual.Error(total, m_volume, m_dx);
    }
    amrex::Print() << std::setprecision(17) << "WALL_REACTION step=" << step
                   << " correction=" << Norm(reaction.impulse)
                   << " couple=" << Norm(reaction.torque)
                   << " total=" << Norm(total.impulse)
                   << " moment=" << Norm(total.torque)
                   << " loads=" << int(m_loads) << " error=" << load_error
                   << "\n";
    amrex::Print() << std::setprecision(17) << "WALL_FEEDBACK step=" << step
                   << " error=" << reaction_error << " factor="
                   << *std::min_element(factors.begin(), factors.end())
                   << " groups=" << factors.size() << " limited=" << limited
                   << " requested_l1=" << shear.requested
                   << " withheld_l1=" << shear.withheld << "\n";
    if (study)
      study->passed &= reaction_error < 1.e-10 && load_error < 1.e-10;
    else
      AMREX_ALWAYS_ASSERT(reaction_error < 1.e-10 && load_error < 1.e-10);
    return error;
  }

public:
  std::optional<wall::Sensitivity> study;
  std::optional<wall::WallLimitBands> bands;
  void EnableBands(std::vector<case_io::EbBlock> const& blocks, bool locate,
                   bool trace, bool energy) {
    bands.emplace(blocks, m_guard.Groups(), m_dx);
    m_locate = locate;
    if (trace)
      m_trace.emplace(blocks, m_guard.Groups());
    if (energy)
      m_energy.emplace(blocks, m_guard.Groups(), m_volume);
  }
  void Finish() {
    if (bands)
      bands->Flush();
    if (m_trace)
      m_trace->Close();
    if (m_energy)
      m_energy->Flush();
    if (m_readback)
      m_readback->Close();
  }
  WallLiveAudit(std::vector<case_io::EbBlock> const& blocks, int n,
                amrex::BoxArray const& boxes,
                amrex::DistributionMapping const& mapping,
                amrex::Geometry const& geometry, bool feedback, bool loads)
      : m_guard(blocks, n, boxes, mapping),
        m_incident(blocks, n, boxes, mapping,
                   geometry.CellSize(0) * geometry.CellSize(1) *
                       geometry.CellSize(2)),
        m_plan(blocks, n, boxes, mapping, m_guard.Columns()), m_loads(loads),
        m_n(n), m_volume(geometry.CellSize(0) * geometry.CellSize(1) *
                         geometry.CellSize(2)),
        m_dx(geometry.CellSize(0)) {
    if (feedback && amrex::ParallelDescriptor::NProcs() == 1) {
      wall::ManufacturedContact();
      m_reflection.emplace(blocks, geometry, n);
    }
    for (auto const& key : m_guard.Columns())
      m_column.emplace(key, int(m_column.size()));
    for (auto const& block : blocks) {
      if (m_reflection)
        for (auto const& source : block.sources)
          for (auto const& row : source.guards)
            m_rows.emplace_back(source.source, row);
      for (auto const& s : block.stencils)
        m_facets.push_back({s.facet, s.normal, s.area});
      m_spin.insert(m_spin.end(), block.spin.begin(), block.spin.end());
    }
  }
  void Enable(ibm::ReflectedTransportCorrection& correction,
              DistributionFab const& state, amrex::Geometry const& geometry,
              double dt, std::vector<SurfelBoxData> const& fluid) {
    m_dt = dt;
    AMREX_ALWAYS_ASSERT(m_dx == m_dt && m_volume == m_dx * m_dx * m_dt);
    m_view.emplace(ibm::WallStepView::Enable(correction));
    if (auto const* fb = m_view->feedback) {
      auto const center = correction.MomentCenter();
      if (m_reflection) {
        double const error =
            wall::Norm(wall::Add(m_reflection->Center(), center, -1.));
        if (study)
          amrex::Print() << std::setprecision(17) << "WALL_ORIGIN plain_cells="
                         << m_reflection->PlainError() / m_dx
                         << " error_cells=" << error / m_dx << "\n";
        AMREX_ALWAYS_ASSERT(error < 1.e-11 * m_dx);
      }
      m_readback.emplace(*fb, state, geometry, fluid,
                         m_reflection ? m_reflection->Center() : center);
      if (m_locate)
        m_readback->Locate();
      if (m_trace)
        m_readback->Bind(*m_trace, *fb);
      if (m_energy)
        m_energy->Bind(*m_view, m_spin, m_n, m_column, m_guard.ColumnGroups());
    }
    auto const& sources = m_view->transport.Sources();
    m_incident.Bind(sources, m_guard.Rows());
    for (auto const& s : sources)
      m_source.emplace(Key{s.cell, s.incoming_direction}, int(m_source.size()));
  }
  void Readback(int completed, DistributionFab const& state,
                PhysicalPopulationReader const& reader) {
    if ((completed > 0 || m_energy) && m_readback) {
      auto const observed =
          m_readback->Check(completed, state, reader, *m_view->feedback,
                            bands.has_value(), m_trace ? &*m_trace : nullptr);
      if (m_energy)
        m_energy->Observe(completed, *m_view->feedback, *m_readback, observed);
    }
  }
  void Begin(ibm::ReflectedTransportCorrection const& impl) {
    m_before = Body(impl);
  }
  auto Targets() const { return wall::Read(m_view->targets); }
  void Check(int step, ibm::ReflectedTransportCorrection const& impl) {
    using wall::Read;
    namespace mpi = amrex::ParallelDescriptor;
    auto const& delta = m_plan.Apply(m_incident.Residual(*m_view));
    auto const changes = Read(delta);
    auto const factors =
        Read(m_guard.Evaluate(m_incident.Available(*m_view), delta));
    if (bands) {
      auto const& guard = m_view->feedback->Guard();
      AMREX_ALWAYS_ASSERT(guard.Groups() == m_guard.Groups());
      auto const final = Read(guard.FinalFactors());
      auto const rhs = Read(m_plan.OrderedResidual());
      bands->Record(step, factors, final, rhs);
      if (m_energy)
        m_energy->Prepare(step, *m_view, rhs, final, changes);
      if (m_trace)
        m_trace->Groups(step + 1, factors, final, rhs);
    }
    double theta = 1.;
    for (double factor : factors) {
      AMREX_ALWAYS_ASSERT(factor > 0. && factor <= 1.);
      theta = std::min(theta, factor);
    }
    mpi::ReduceRealMin(theta);
    double const error =
        mpi::NProcs() == 1 ? CheckBalance(step, changes, factors, impl) : 0.;
    double peak = 0;
    std::uint64_t digest = 0;
    for (auto const& spin : m_spin)
      for (auto const& d : spin.deposits) {
        auto const value =
            changes.at(m_column.at(Column(spin.center, d.q, d.code)));
        AMREX_ALWAYS_ASSERT(std::isfinite(value));
        peak = std::max(peak, std::abs(value));
        std::uint64_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        for (int coord : spin.center)
          bits = (bits ^ unsigned(coord)) * 1099511628211ULL;
        digest +=
            ((bits ^ unsigned(d.q)) * 1099511628211ULL) ^ unsigned(d.code);
      }
    mpi::ReduceRealMax(peak);
    BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &digest, 1, MPI_UINT64_T,
                                 MPI_SUM, mpi::Communicator()));
    amrex::Print() << std::setprecision(17) << "WALL_LIVE step=" << step
                   << " peak=" << peak << " digest=" << digest
                   << " error=" << error << " theta=" << theta << "\n";
  }
};
} // namespace lbm3d::tests
#endif
