#ifndef LBM3D_WALL_LIVE_AUDIT_H_
#define LBM3D_WALL_LIVE_AUDIT_H_
#include <WallFeedback.H>
#include <WallIncidentPlan.H>
#include <WallResponsePlan.H>
#include <WallReturnGuard.H>
#include <AMReX_Print.H>
#include <cstring>
#include <optional>
#include <iomanip>

namespace lbm3d::tests {
// Independent checks before any shear limiter. In serial, sum the actual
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
  std::vector<std::pair<Cell, Point>> m_facets;
  int m_n;
  double m_volume;
  Key Column(Cell const& source, int q, int code) const {
    return {case_io::WallFacetCell(source, m_n, std::abs(code)),
            code > 0 ? q : d3q19::opposite[q]};
  }
  static Point Direction(int q) {
    return {double(d3q19::cx[q]), double(d3q19::cy[q]), double(d3q19::cz[q])};
  }
  template <class T> static auto Read(amrex::Gpu::DeviceVector<T> const& data) {
    std::vector<T> values(data.size());
    if (!values.empty())
      amrex::Gpu::copy(amrex::Gpu::deviceToHost, data.begin(), data.end(),
                       values.begin());
    return values;
  }
  // Reconstruct the solid reaction directly from the deposition moments.
  // This bypasses both the force-couple transfer matrices and AA routing.
  void CheckFeedback(int step, std::vector<double> const& changes) {
    auto const& fb = *m_view->feedback;
    auto const& guard = fb.Guard();
    AMREX_ALWAYS_ASSERT(guard.Columns() == m_guard.Columns());
    auto const& groups = guard.ColumnGroups();
    auto const factors = Read(guard.FinalFactors());
    auto const arms = Read(fb.Arms());
    std::map<Cell, Point> positions;
    for (std::size_t i = 0; i < arms.size(); ++i)
      positions.emplace(fb.Receivers()[i], arms[i]);
    Point impulse{}, torque{};
    fb.Reaction(guard.CorrectedMass().data(), impulse, torque);
    std::map<Cell, int> facet_groups;
    double minimum = 1.;
    for (auto const& spin : m_spin) {
      auto const& r = positions.at(spin.center);
      for (auto const& d : spin.deposits) {
        auto const column = m_column.at(Column(spin.center, d.q, d.code));
        facet_groups.emplace(guard.Columns()[column].first, groups.at(column));
        double const factor = factors.at(groups.at(column));
        AMREX_ALWAYS_ASSERT(factor > 0. && factor <= 1.);
        minimum = std::min(minimum, factor);
        double const delta = changes.at(column) * factor;
        auto const c = Direction(d.q);
        for (int axis = 0; axis < 3; ++axis) {
          int const j = (axis + 1) % 3, k = (axis + 2) % 3;
          impulse[axis] -= d.volume * c[axis] * delta;
          torque[axis] -= ((d.volume * r[j] + d.offset[j]) * c[k] -
                           (d.volume * r[k] + d.offset[k]) * c[j]) *
                          delta;
        }
      }
    }
    // Compare owner-only statistics against the input in original facet
    // order. No packed response offsets or group spans are used here.
    auto const rhs = Read(m_incident.Residual(*m_view));
    double requested = 0., withheld = 0.;
    for (std::size_t i = 0; i < m_facets.size(); ++i) {
      double const norm =
          std::hypot(rhs[3 * i], rhs[3 * i + 1], rhs[3 * i + 2]);
      requested += norm;
      withheld += norm * (1. - factors.at(facet_groups.at(m_facets[i].first)));
    }
    auto const summary = fb.LocalLimitSummary();
    AMREX_ALWAYS_ASSERT(
        summary[0] == factors.size() &&
        summary[1] == std::count_if(factors.begin(), factors.end(),
                                    [](double f) { return f < 1.; }) &&
        std::abs(summary[2] - requested) < 1.e-11 * (1. + requested) &&
        std::abs(summary[3] - withheld) < 1.e-11 * (1. + withheld));
    auto const before = Read(fb.BaseMass()),
               after = Read(guard.CorrectedMass());
    double mass = 0.;
    for (std::size_t i = 0; i < before.size(); ++i) {
      AMREX_ALWAYS_ASSERT(after.at(i) > 0. && std::isfinite(after[i]));
      mass += after[i] - before[i];
    }
    double error = std::abs(mass) / m_volume;
    for (int axis = 0; axis < 3; ++axis) {
      AMREX_ALWAYS_ASSERT(std::isfinite(impulse[axis]) &&
                          std::isfinite(torque[axis]));
      error =
          std::max({error, std::abs(impulse[axis]) / m_volume,
                    std::abs(torque[axis]) / (m_volume * std::cbrt(m_volume))});
    }
    amrex::Print() << std::setprecision(17) << "WALL_FEEDBACK step=" << step
                   << " error=" << error << " factor=" << minimum << "\n";
    AMREX_ALWAYS_ASSERT(error < 1.e-10);
  }
  double CheckBalance(std::vector<double> const& changes) const {
    auto const trace = Read(m_view->transport.WallTrace());
    auto const targets = Read(m_view->targets);
    struct Balance {
      double mass = 0;
      Point bounce{}, impulse{};
    };
    std::map<Cell, Balance> totals;
    std::map<Cell, double> density;
    for (std::size_t i = 0; i < m_facets.size(); ++i)
      density.emplace(m_facets[i].first, targets[i].rho);
    for (auto const& spin : m_spin) {
      for (auto const& d : spin.deposits) {
        auto const key = Column(spin.center, d.q, d.code);
        auto const offset = 4L * m_source.at({spin.center, d.q});
        double incident = d.volume * (trace[offset] -
                                      density.at(key.first) *
                                          d3q19::weight_numerators[d.q] / 36.);
        for (int j = 0; j < 3; ++j)
          incident += trace[offset + 1 + j] * d.offset[j];
        double const delta = d.volume * changes.at(m_column.at(key));
        auto const c = Direction(key.second);
        auto& balance = totals[key.first];
        balance.mass += delta;
        for (int j = 0; j < 3; ++j) {
          balance.bounce[j] -= 2 * incident * c[j];
          balance.impulse[j] -= delta * c[j];
        }
      }
      for (auto const& p : spin.returns) {
        auto const early = Column(spin.center, p.q, p.earlier),
                   late = Column(spin.center, p.q, p.later);
        double const incident = p.volume * changes.at(m_column.at(early));
        auto const c = Direction(late.second);
        for (int j = 0; j < 3; ++j)
          totals[late.first].bounce[j] -= 2 * incident * c[j];
      }
    }
    double error = 0;
    AMREX_ALWAYS_ASSERT(totals.size() == m_facets.size());
    for (std::size_t i = 0; i < m_facets.size(); ++i) {
      auto const& [facet, normal] = m_facets[i];
      auto const& b = totals.at(facet);
      error = std::max(error, std::abs(b.mass) / m_volume);
      double projection = 0;
      for (int j = 0; j < 3; ++j)
        projection += normal[j] * b.bounce[j];
      for (int j = 0; j < 3; ++j) {
        double const delivered =
            b.bounce[j] - normal[j] * projection + b.impulse[j];
        double const difference = delivered / m_volume - targets[i].impulse[j];
        AMREX_ALWAYS_ASSERT(std::isfinite(difference));
        error = std::max(error, std::abs(difference));
      }
    }
    AMREX_ALWAYS_ASSERT(error < 1.e-10);
    return error;
  }

public:
  WallLiveAudit(std::vector<case_io::EbBlock> const& blocks, int n,
                amrex::BoxArray const& boxes,
                amrex::DistributionMapping const& mapping, double volume)
      : m_guard(blocks, n, boxes, mapping),
        m_incident(blocks, n, boxes, mapping, volume),
        m_plan(blocks, n, boxes, mapping, m_guard.Columns()), m_n(n),
        m_volume(volume) {
    for (auto const& key : m_guard.Columns())
      m_column.emplace(key, int(m_column.size()));
    for (auto const& block : blocks) {
      for (auto const& s : block.stencils)
        m_facets.emplace_back(s.facet, s.normal);
      m_spin.insert(m_spin.end(), block.spin.begin(), block.spin.end());
    }
  }
  void Enable(ibm::ReflectedTransportCorrection& correction) {
    m_view.emplace(ibm::WallStepView::Enable(correction));
    auto const& sources = m_view->transport.Sources();
    m_incident.Bind(sources, m_guard.Rows());
    for (auto const& s : sources)
      m_source.emplace(Key{s.cell, s.incoming_direction}, int(m_source.size()));
  }
  void Check(int step) {
    namespace mpi = amrex::ParallelDescriptor;
    auto const& delta = m_plan.Apply(m_incident.Residual(*m_view));
    auto const changes = Read(delta);
    auto const factors =
        Read(m_guard.Evaluate(m_incident.Available(*m_view), delta));
    double theta = 1.;
    for (double factor : factors) {
      AMREX_ALWAYS_ASSERT(factor > 0. && factor <= 1.);
      theta = std::min(theta, factor);
    }
    mpi::ReduceRealMin(theta);
    double const error = mpi::NProcs() == 1 ? CheckBalance(changes) : 0.;
    if (mpi::NProcs() == 1 && m_view->feedback)
      CheckFeedback(step, changes);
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
