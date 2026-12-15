#ifndef LBM3D_TESTS_WALL_SENSITIVITY_H_
#define LBM3D_TESTS_WALL_SENSITIVITY_H_

#include "WallShearAudit.H"
#include <Spalding.H>
#include <set>

namespace lbm3d::tests::wall {
// Independent host diagnostic for cancellation on tiny EB2 faces. Integrate
// the unlimited columns in extended precision, including earlier contacts.
// This replay cannot override the FP64 balance or its acceptance threshold.
struct ContactReference {
  std::array<long double, 3> bounce{}, direct{};
  double volume = 0.;
  void Hit(Point const& c, case_io::WallDeposit const& d, double const* trace,
           long double rho, long double delta) {
    double const w = d3q19::weight_numerators[d.q] / 36.;
    long double mass = d.volume * (trace[0] - rho * w);
    for (int j = 0; j < 3; ++j)
      mass += static_cast<long double>(trace[j + 1]) * d.offset[j];
    volume += d.volume;
    for (int j = 0; j < 3; ++j) {
      bounce[j] -= 2 * mass * c[j];
      direct[j] -= d.volume * delta * c[j];
    }
  }
  void Return(Point const& c, long double v, long double delta) {
    for (int j = 0; j < 3; ++j)
      bounce[j] -= 2 * v * delta * c[j];
  }
  double Error(Point const& n, Point const& target) const {
    long double nn = 0., pressure = 0., square = 0.;
    for (int j = 0; j < 3; ++j) {
      nn += static_cast<long double>(n[j]) * n[j];
      pressure += bounce[j] * n[j];
    }
    for (int j = 0; j < 3; ++j) {
      long double const x =
          bounce[j] - pressure / nn * n[j] + direct[j] - target[j];
      square += x * x;
    }
    return double(std::sqrt(square));
  }
};

// Serial validation only. Compare two precomputed stencils on the SAME old
// state, while the solver advances only the selected one. Never use the
// replay result to set the wall target or the production positivity factor.
class Sensitivity {
  using Row = case_io::WallStencil;
  struct Feature {
    bool cross = false, corner = false;
    bool repeated = false;
    double factor = 1., loss = 0.;
  };
  struct Bin {
    long count = 0;
    double area = 0., limited = 0., distance = 0., y_plus = 0., peak = 0.;
    double support = 0., cross = 0., shifted = 0., changed = 0.;
    double target = 0., loss = 0., height = 0., interpolation = 0.,
           combined = 0.;
  };
  std::vector<Row> m_reference;
  std::vector<Feature> m_features;
  std::array<Bin, 4> m_bins{};
  double m_dx;
  // Geometric diagnostic only. Nearby EB2 subcells of a re-entrant edge
  // face one another on the fluid side. Use a half-subcell projection
  // deadband and at least 60 degrees between the two solid-facing normals.
  static bool Facing(Row const& a, Row const& b, int n) {
    Point r{};
    for (int d = 0; d < 3; ++d)
      r[d] = b.facet[d] - a.facet[d];
    return Dot(r, r) <= double(n * n) && Dot(a.normal, b.normal) <= .5 &&
           Dot(a.normal, r) < -.5 && Dot(b.normal, r) > .5;
  }
  static Point Traction(Point const& tangential, double rho, double distance,
                        double nu) {
    auto const speed = Norm(tangential);
    auto const result = SpaldingLaw::Solve(speed, distance, nu, rho);
    AMREX_ALWAYS_ASSERT(result.converged);
    return Add({}, tangential,
               speed > 0 ? -result.stress_magnitude / speed : 0.);
  }

public:
  bool passed = true;
  Sensitivity(std::vector<Row> reference, std::vector<Row> const& rows,
              amrex::BoxArray const& boxes, int n, double dx)
      : m_reference(std::move(reference)), m_features(rows.size()), m_dx(dx) {
    AMREX_ALWAYS_ASSERT(!rows.empty() && m_reference.size() == rows.size());
    std::map<Cell, std::vector<std::size_t>> nearby;
    std::set<Cell> unique;
    std::set<std::pair<int, Cell>> cross;
    long links = 0, remote = 0;
    std::map<double, double> areas;
    for (std::size_t i = 0; i < rows.size(); ++i) {
      auto const& row = rows[i];
      auto const& ref = m_reference[i];
      AMREX_ALWAYS_ASSERT(ref.facet == row.facet && ref.normal == row.normal &&
                          ref.area == row.area);
      Cell cell{};
      for (int d = 0; d < 3; ++d)
        cell[d] = amrex::coarsen(row.facet[d], n);
      auto const boxes_here = boxes.intersections(
          amrex::Box(amrex::IntVect(cell), amrex::IntVect(cell)));
      AMREX_ALWAYS_ASSERT(boxes_here.size() == 1);
      int const owner = boxes_here.front().first;
      for (auto const& e : row.support) {
        ++links;
        unique.insert(e.cell);
        if (!boxes[owner].contains(amrex::IntVect(e.cell))) {
          ++remote;
          m_features[i].cross = true;
          cross.emplace(owner, e.cell);
        }
      }
      areas[row.distance] += row.area * dx * dx;
      for (int x = -1; x <= 1; ++x)
        for (int y = -1; y <= 1; ++y)
          for (int z = -1; z <= 1; ++z) {
            auto const it =
                nearby.find({cell[0] + x, cell[1] + y, cell[2] + z});
            if (it != nearby.end())
              for (auto j : it->second)
                if (Facing(row, rows[j], n))
                  m_features[i].corner = m_features[j].corner = true;
          }
      nearby[cell].push_back(i);
    }
    amrex::Print() << std::setprecision(17)
                   << "WALL_SUPPORT facets=" << rows.size() << " dx=" << dx
                   << " links=" << links << " sources=" << unique.size()
                   << " cross_links=" << remote
                   << " cross_sources=" << cross.size() << "\n";
    for (auto const& [distance, area] : areas)
      amrex::Print() << std::setprecision(17)
                     << "WALL_DISTANCE cells=" << distance << " area=" << area
                     << "\n";
  }
  auto const& Reference() const { return m_reference; }
  void Capture(std::size_t i, Balance const& balance, double factor,
               Point const& goal, Point const& normal) {
    auto& f = m_features.at(i);
    f.repeated = balance.repeated;
    f.factor = factor;
    f.loss = Norm(Add(goal, balance.applied.Delivered(normal), -1.));
  }
  template <class Lookup>
  void Observe(std::size_t i, Row const& row, Point const& u, double rho,
               double stress, double nu, Lookup const& lookup) {
    auto const& ref = m_reference[i];
    auto const& f = m_features[i];
    auto& bin = m_bins[2 * int(f.corner) + int(f.repeated)];
    Point ur{};
    double density = 0;
    for (auto const& e : ref.support) {
      auto const& sample = lookup(e.cell);
      density += e.weight * sample.rho;
      ur = Add(ur, sample.velocity, e.weight);
    }
    // Hold the reference height while exchanging interpolants, then
    // change height at fixed candidate velocity and density.
    auto const base =
        Traction(Tangent(ur, row.normal), density, ref.distance, nu);
    auto const fixed = Traction(u, rho, ref.distance, nu);
    auto const now = Traction(u, rho, row.distance, nu);
    double const y = row.distance * std::sqrt(stress / rho) / nu;
    double const a = row.area * m_dx * m_dx;
    AMREX_ALWAYS_ASSERT(std::isfinite(y) &&
                        std::abs(Norm(now) - stress) < 1.e-11);
    ++bin.count;
    bin.area += a;
    bin.distance += a * row.distance;
    bin.y_plus += a * y;
    bin.peak = std::max(bin.peak, y);
    bin.support += a * row.support.size();
    if (f.cross)
      bin.cross += a;
    if (row.tangent_shift > 0)
      bin.shifted += a;
    if (row.distance != ref.distance)
      bin.changed += a;
    if (f.factor < 1.)
      bin.limited += a;
    bin.target += a * m_dx * stress;
    bin.loss += f.loss;
    bin.interpolation += a * m_dx * Norm(Add(fixed, base, -1.));
    bin.height += a * m_dx * Norm(Add(now, fixed, -1.));
    bin.combined += a * m_dx * Norm(Add(now, base, -1.));
  }
  void Print(int step) {
    for (int k = 0; k < 4; ++k) {
      auto const& b = m_bins[k];
      if (!b.count)
        continue;
      amrex::Print() << std::setprecision(17)
                     << "WALL_SENSITIVITY step=" << step << " region=" << k
                     << " facets=" << b.count << " area=" << b.area
                     << " distance=" << b.distance << " y_plus=" << b.y_plus
                     << " peak=" << b.peak << " support=" << b.support
                     << " cross=" << b.cross << " shifted=" << b.shifted
                     << " changed=" << b.changed << " limited=" << b.limited
                     << " target=" << b.target << " loss=" << b.loss
                     << " height=" << b.height
                     << " interpolation=" << b.interpolation
                     << " combined=" << b.combined << "\n";
    }
    m_bins = {};
  }
};
} // namespace lbm3d::tests::wall
#endif
