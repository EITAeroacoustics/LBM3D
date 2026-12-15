#ifndef LBM3D_TESTS_WALL_SHEAR_AUDIT_H_
#define LBM3D_TESTS_WALL_SHEAR_AUDIT_H_
#include "WallReadback.H"
#include <PopulationReserve.H>

namespace lbm3d::tests::wall {
// All impulses here act on the fluid. An earlier correction changes the
// incident mass at later hits. Its normal pressure is not a shear force.
struct Contact {
  Point reflection{}, direct{}, returns{};
  double mass = 0.;
  void Hit(Point const& c, double incident, double change) {
    reflection = Add(reflection, c, -2. * incident);
    direct = Add(direct, c, -change);
    mass += change;
  }
  void Return(Point const& c, double change) {
    returns = Add(returns, c, -2. * change);
  }
  Point Delivered(Point const& normal) const {
    return Add(Tangent(Add(reflection, returns), normal), direct);
  }
};

inline void ManufacturedContact() {
  // Two equally weighted wall links, positive x slip, wall normal +y.
  // The limited increment halves the baseline shear. The solid has a
  // negative x increment at y=3, hence positive torque about z.
  Point const n{0., 1., 0.};
  for (double sign : {-1., 1.}) {
    Contact contact;
    Load body;
    for (double x : {-1., 1.}) {
      Point const c{x, 1., 0.};
      double const change = -sign * x / 16.;
      contact.Hit(c, 1. + sign * x / 16., change);
      body.Accumulate(c, change, {0., 3. * change, 0.});
    }
    auto const impulse = contact.Delivered(n);
    AMREX_ALWAYS_ASSERT(contact.mass == 0. && impulse[0] == -sign / 8. &&
                        Dot(n, impulse) == 0.);
    AMREX_ALWAYS_ASSERT(body.impulse[0] == -sign / 8. &&
                        body.torque[2] == 3. * sign / 8.);
    contact.Return({-1., -1., 0.}, sign / 16.);
    AMREX_ALWAYS_ASSERT(Norm(contact.Delivered(n)) == 0.);
  }
}

struct Facet {
  Cell cell;
  Point normal;
  double area;
};
struct Balance {
  Contact full, applied;
  int group = -1;
  bool repeated = false;
};

// Reconstruct the complete fixed-wall reaction before adding the shear
// increment. Odd departure routes determine mass and first moment. Integrate
// the affine trace about the lower corner using the raw EB2 second moment.
class ReflectionAudit {
  struct Hit {
    Cell cell;
    int q;
    Point lower, centroid;
    case_io::TransportMoment odd{};
    std::array<double, 6> second;
  };
  std::vector<Hit> m_hits;
  Point m_center{}, m_plain{};

public:
  ReflectionAudit(std::vector<case_io::EbBlock> const& blocks,
                  amrex::Geometry const& geometry, int n) {
    auto lower = [&](Cell const& cell) {
      Point p{};
      for (int d = 0; d < 3; ++d)
        p[d] = geometry.ProbLo(d) +
               (cell[d] - geometry.Domain().smallEnd(d)) * geometry.CellSize(d);
      return p;
    };
    double const dx = geometry.CellSize(0);
    long double area = 0;
    double plain_area = 0;
    std::array<long double, 3> first{};
    std::map<Cell, double> surfaces;
    for (auto const& block : blocks) {
      for (auto const& s : block.stencils) {
        Cell owner{};
        for (int d = 0; d < 3; ++d)
          owner[d] = amrex::coarsen(s.facet[d], n);
        surfaces[owner] += s.area * dx * dx;
      }
      for (auto const& b : block.boundaries) {
        auto const p = Add(lower(b.cell), b.centroid);
        area += b.area;
        plain_area += b.area;
        m_plain = Add(m_plain, p, b.area);
        for (int d = 0; d < 3; ++d)
          first[d] += static_cast<long double>(p[d]) * b.area;
        surfaces[b.cell] -= b.area;
      }
      for (auto const& source : block.sources) {
        for (int q = 1; q < 19; ++q) {
          auto const& direction = source.directions[q];
          case_io::TransportMoment odd{};
          for (auto const& route : direction.routes)
            if (route.reflections % 2) {
              odd.volume += route.departure.volume;
              odd.first_moment =
                  Add(odd.first_moment, route.departure.first_moment);
            }
          if (odd.volume > 0.)
            m_hits.push_back(
                {source.source, q, lower(source.source),
                 Add({}, source.fluid.first_moment, 1. / source.fluid.volume),
                 odd, direction.impulse_second});
        }
      }
    }
    AMREX_ALWAYS_ASSERT(area > 0. && !m_hits.empty());
    for (auto const& entry : surfaces)
      AMREX_ALWAYS_ASSERT(std::abs(entry.second) < 1.e-11 * dx * dx);
    for (int d = 0; d < 3; ++d) {
      m_center[d] = double(first[d] / area);
      m_plain[d] /= plain_area;
    }
  }
  Point const& Center() const { return m_center; }
  double PlainError() const { return Norm(Add(m_plain, m_center, -1.)); }
  Load Integrate(std::map<std::pair<Cell, int>, int> const& sources,
                 std::vector<double> const& trace) const {
    Load body;
    constexpr int index[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
    for (auto const& hit : m_hits) {
      auto const k = 4L * sources.at({hit.cell, hit.q});
      Point const slope{trace[k + 1], trace[k + 2], trace[k + 3]};
      double const intercept = trace[k] - Dot(hit.centroid, slope);
      double const mass =
          hit.odd.volume * intercept + Dot(hit.odd.first_moment, slope);
      Point first = Add({}, hit.odd.first_moment, intercept);
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
          first[i] += hit.second[index[i][j]] * slope[j];
      first = Add(first, Add(hit.lower, m_center, -1.), mass);
      body.Accumulate(Direction(hit.q), 2. * mass, Add({}, first, 2.));
    }
    return body;
  }
};

// Serial replay only. Decode the raw guard records rather than using
// the packed GPU constraints. Earlier two-sided hits contribute their
// mean, but each side of the current hit must independently stay positive.
struct ReturnReplay {
  struct Limit {
    double factor = 1., room = 0.;
    int depth = 0;
  };
  std::vector<Limit> limits;
  explicit ReturnReplay(std::size_t groups) : limits(groups) {}
  template <class Column>
  void CheckRow(case_io::EbWallGuard const& row, double const* trace,
                Column column, std::vector<int> const& groups,
                std::vector<double> const& changes) {
    double lower = trace[0];
    for (int d = 0; d < 3; ++d)
      lower += std::min(trace[1 + d] * row.low[d], trace[1 + d] * row.high[d]);
    double const room =
        AvailableMass(lower, 1., d3q19::weight_numerators[row.q] / 36.);
    AMREX_ALWAYS_ASSERT(room > 0.);
    double prefix = 0., budget = 0.;
    int depth = 0;
    constexpr int radix = case_io::EbWallGuard::radix;
    for (int record : row.contacts) {
      int const code = std::abs(record);
      int const sign = depth % 2 ? -1 : 1;
      int const sides = code / radix ? 2 : 1;
      double sum = 0., magnitude = 0.;
      for (int side = 0; side < sides; ++side) {
        int const id = column(sign * (side ? code / radix : code % radix));
        double const change = changes.at(id);
        double const cost = 1024. * std::numeric_limits<double>::epsilon() *
                                (budget + std::abs(change)) -
                            (prefix + change);
        auto& limit = limits.at(groups.at(id));
        if (cost > room && room / cost < limit.factor)
          limit = {room / cost, room, depth + 1};
        sum += change;
        magnitude += std::abs(change);
      }
      prefix += sum / sides;
      budget += magnitude / sides;
      ++depth;
      if (record < 0) {
        prefix = budget = 0.;
        depth = 0;
      }
    }
    AMREX_ALWAYS_ASSERT(depth == 0);
  }
  void Report(int step, std::vector<double> const& first,
              std::vector<double> const& final) const {
    int initial = 0, later = 0, receiver = 0, both = 0;
    double minimum = std::numeric_limits<double>::max();
    for (std::size_t g = 0; g < limits.size(); ++g) {
      auto const& limit = limits[g];
      AMREX_ALWAYS_ASSERT(std::abs(limit.factor - first.at(g)) < 1.e-11 &&
                          final.at(g) <= first[g]);
      if (first[g] < 1.) {
        AMREX_ALWAYS_ASSERT(limit.depth > 0);
        if (limit.depth == 1)
          ++initial;
        else
          ++later;
        minimum = std::min(minimum, limit.room);
      }
      if (final[g] < first[g]) {
        ++receiver;
        if (first[g] < 1.)
          ++both;
      }
    }
    amrex::Print() << std::setprecision(17) << "WALL_CONSTRAINT step=" << step
                   << " first_hit=" << initial << " later_hit=" << later
                   << " receiver=" << receiver << " both=" << both
                   << " min_room=" << (initial + later ? minimum : 0.) << "\n";
  }
};

struct ShearSummary {
  double area = 0., single = 0., independent = 0., limited = 0., requested = 0.,
         withheld = 0., gap = 0., increment = 0., multiple_gap = 0.;
  double target = 0., baseline = 0., applied = 0., square = 0., peak = 0.,
         unrestricted = 0., normal = 0.;
  Cell worst{};
  double mismatch = 0., mismatch_area = 0.;
  Cell mismatch_cell{};
  void Record(Facet const& facet, Balance const& b, Point const& goal,
              double factor, bool isolated, double dx, double dt) {
    auto const& n = facet.normal;
    double const a = facet.area * dx * dx;
    AMREX_ALWAYS_ASSERT(a > 0. && std::abs(Norm(n) - 1.) < 1.e-11);
    auto const before = Tangent(b.applied.reflection, n);
    auto const delivered = b.applied.Delivered(n);
    auto const correction = Add(goal, before, -1.);
    auto const loss = Add(goal, delivered, -1.);
    double const stress = Norm(loss) / (a * dt);
    area += a;
    if (!b.repeated)
      single += a;
    if (isolated)
      independent += a;
    if (factor < 1.)
      limited += a;
    else
      unrestricted = std::max(unrestricted, stress);
    target += Norm(goal);
    baseline += Norm(before);
    applied += Norm(delivered);
    requested += Norm(correction);
    increment += Norm(Add(delivered, before, -1.));
    withheld += (1. - factor) * Norm(correction);
    gap += Norm(loss);
    if (b.repeated)
      multiple_gap += Norm(loss);
    normal = std::max(normal, std::abs(Dot(n, delivered)) / (a * dt));
    square += a * stress * stress;
    if (stress > peak || area == a) {
      peak = stress;
      worst = facet.cell;
    }
    // The independently integrated gap should equal the withheld correction.
    double const defect = Norm(Add(loss, correction, factor - 1.)) / (a * dt);
    AMREX_ALWAYS_ASSERT(std::isfinite(defect));
    if (defect > mismatch) {
      mismatch = defect;
      mismatch_area = a;
      mismatch_cell = facet.cell;
    }
  }
  bool Print(int step) const {
    AMREX_ALWAYS_ASSERT(area > 0.);
    bool const passed =
        mismatch < 1.e-10 && normal < 1.e-10 && unrestricted < 1.e-10;
    if (!passed)
      amrex::Print() << std::setprecision(17)
                     << "WALL_SHEAR_FAILURE step=" << step
                     << " mismatch=" << mismatch << " area=" << mismatch_area
                     << " normal=" << normal << " free=" << unrestricted
                     << " facet=" << mismatch_cell[0] << "," << mismatch_cell[1]
                     << "," << mismatch_cell[2] << "\n";
    amrex::Print() << std::setprecision(17) << "WALL_SHEAR step=" << step
                   << " area=" << area << " single=" << single
                   << " independent=" << independent << " limited=" << limited
                   << " target_l1=" << target << " baseline_l1=" << baseline
                   << " applied_l1=" << applied << " loss_l1=" << gap
                   << " increment_l1=" << increment
                   << " multiple_loss=" << multiple_gap
                   << " rms=" << std::sqrt(square / area) << " peak=" << peak
                   << " free_peak=" << unrestricted << " normal=" << normal
                   << " worst=" << worst[0] << "," << worst[1] << ","
                   << worst[2] << "\n";
    return passed;
  }
};
} // namespace lbm3d::tests::wall
#endif
