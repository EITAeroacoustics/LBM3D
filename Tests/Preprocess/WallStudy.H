#ifndef LBM3D_TESTS_WALL_STUDY_H_
#define LBM3D_TESTS_WALL_STUDY_H_

#include "WallKinematics.H"

namespace lbm3d::tests {

// Single-rank sphere experiment. Physical directions, piecewise constant
// post-collision populations. No active set, clipping, or spin redistribution.
inline void WallReplay::Study(double omega, int iterations, double boundary,
                              std::vector<unsigned char> const& inside) const {
  LBM_TEST_CHECK(!m_corner && m_paths.size() == m_contacts.size() &&
                 inside.size() == m_contacts.size());
  auto half = [](Cell const& cell) {
    return cell[0] >= 1 && cell[0] < 11 && cell[1] >= 1 && cell[1] < 6 &&
           cell[2] >= 1 && cell[2] < 11;
  };
  std::vector<Point> centers(cells);
  std::vector<int> region(cells);
  std::vector<Field> initial(cells);
  for (auto const& cell : m_geometry) {
    if (!cell.fluid.volume)
      continue;
    int const index = Index(cell.source);
    auto& center = centers[index];
    for (int d = 0; d < 3; ++d)
      center[d] = cell.source[d] +
                  cell.fluid.first_moment[d] / cell.fluid.volume - m_center[d];
    region[index] = half(cell.source);
    for (int q = 0; q < d3q19::ndir; ++q) {
      auto const c = Direction(q);
      initial[index][q] = Weight(q) * (Density(center) + 0.002 * c[0] * c[1]);
    }
  }
  Kinematics const kinematics{*this, centers, omega};
  kinematics.Geometry();
  enum class Rule { Rigid, Local, Tangent };
  for (auto rule : {Rule::Rigid, Rule::Local, Rule::Tangent}) {
    auto const label = rule == Rule::Rigid   ? "rigid"
                       : rule == Rule::Local ? "local"
                                             : "tangent";
    auto state = initial;
    std::vector<Field> post(cells), next(cells);
    std::vector<double> rho(cells);
    double peak_ma = 0, noneq = 0, min_out = 2, min_post = 2, min_target = 2;
    double mass_error = 0, half_error = 0, reference_error = 0, peak_source = 0;
    long double cumulative = 0;
    double last_flux = 0, last_half = 0;
    double torque = 0, centroid_torque = 0, mean_loss = 0, relative_torque = 0;
    double exchange_error = 0, relative_error = 0, control_error = 0;
    double peak_loss = 0, peak_gap = 0, peak_force_gap = 0;
    double worst_incident = 0, worst_delta = 0;
    int completed = 0;
    std::size_t witness = 0;
    for (int step = 1; step <= iterations; ++step) {
      Ledger control, contact, endpoints, relative, gap;
      Point averaging{};
      auto arrival = [&](Point position, int index, Point const& direction,
                         double mass) {
        for (int d = 0; d < 3; ++d)
          position[d] -= centers[index][d];
        auto const moment = Cross(position, direction);
        for (int d = 0; d < 3; ++d)
          averaging[d] += mass * moment[d];
      };
      std::fill(next.begin(), next.end(), Field{});
      long double before = 0, after = 0, half_before = 0, half_after = 0,
                  flux = 0, added = 0, half_added = 0;
      for (auto const& cell : m_geometry) {
        double const volume = cell.fluid.volume;
        if (!volume)
          continue;
        int const source = Index(cell.source);
        auto const& incoming = state[source];
        auto const macro =
            ComputeMoments(incoming.data(), d3q19::cx, d3q19::cy, d3q19::cz);
        rho[source] = macro.rho;
        before += volume * macro.rho;
        half_before += region[source] * volume * macro.rho;
        Point const u{macro.ux, macro.uy, macro.uz};
        peak_ma = std::max(peak_ma, std::sqrt(3 * Dot(u, u)));
        CellCollision<false> collision(incoming.data(), d3q19::cx.data(),
                                       d3q19::cy.data(), d3q19::cz.data(),
                                       MolecularRelaxation{tau}, {}, {}, 0.);
        for (int q = 0; q < d3q19::ndir; ++q) {
          auto const c = Direction(q);
          double const value = collision.PopulationAfterCollision(
              incoming[q], Weight(q), c[0], c[1], c[2]);
          LBM_TEST_CHECK(std::isfinite(value) && value > 0);
          control.Add(centers[source], c, volume * incoming[q]);
          post[source][q] = value;
          min_post = std::min(min_post, value / Weight(q));
          noneq = std::max(
              noneq,
              std::abs(value - Equilibrium(Weight(q), c[0], c[1], c[2],
                                           macro.rho, u[0], u[1], u[2])));
          for (auto const& route : cell.directions[q].routes) {
            if (route.reflections)
              continue;
            int const target = Index(route.target);
            double const mass = value * route.departure.volume;
            // Unwrap only the periodic angular flux. The cell average is
            // evaluated in the image containing the actual target centroid.
            Point position{}, wrap{};
            for (int d = 0; d < 3; ++d) {
              wrap[d] = route.target[d] < 0
                            ? -size
                            : (route.target[d] >= size ? size : 0);
              position[d] =
                  route.target[d] - wrap[d] - m_center[d] +
                  route.arrival.first_moment[d] / route.arrival.volume;
            }
            auto const periodic = Cross(wrap, c);
            for (int d = 0; d < 3; ++d)
              control.torque[d] -= mass * periodic[d];
            arrival(position, target, c, mass);
            next[target][q] += mass;
            flux += (region[source] - region[target]) * mass;
          }
        }
      }
      for (std::size_t i = 0; i < m_paths.size(); ++i) {
        auto const& path = m_paths[i];
        auto const& event = m_contacts[i];
        LBM_TEST_CHECK(path.hits == 1);
        int const q = path.q, out = d3q19::opposite[q];
        auto const c = Direction(q);
        double const incoming = post[path.source][q] / Weight(q);
        double const weight = path.volume * Weight(q);
        double delta = 0;
        // In the split case each facet contributes its own relative
        // velocity AND its own mass change. Averaging both first is biased.
        for (int slot : {event.first, event.second}) {
          if (slot < 0)
            continue;
          double const share = event.second < 0 ? 1. : 0.5;
          Point const normal =
              rule == Rule::Tangent ? m_columns[slot].normal : Point{};
          auto const velocity = WallVelocity(event.arm, normal, m_axis, omega);
          double const change =
              MovingChange(event.arm, normal, m_axis, c, omega,
                           rule == Rule::Local ? rho[path.source] : 1.);
          delta += share * change;
          Point inbound{}, outbound{};
          for (int d = 0; d < 3; ++d) {
            inbound[d] = c[d] - velocity[d];
            outbound[d] = -c[d] - velocity[d];
          }
          relative.Add(event.arm, inbound, share * weight * incoming);
          relative.Add(event.arm, outbound,
                       -share * weight * (incoming + change));
          gap.Add(event.arm, velocity, share * weight * change);
        }
        double const outgoing = incoming + delta;
        LBM_TEST_CHECK(std::isfinite(outgoing));
        if (outgoing < min_out) {
          min_out = outgoing;
          witness = i;
          worst_incident = incoming;
          worst_delta = delta;
        }
        contact.Add(event.arm, c, weight * (incoming + outgoing));
        endpoints.Add(path.departure, c, weight * incoming);
        endpoints.Add(path.arrival, Direction(out), -weight * outgoing);
        arrival(path.arrival, path.target, Direction(out), weight * outgoing);
        // Follow each segment separately, using the actual mass on that leg.
        flux += weight * ((region[path.source] - inside[i]) * incoming +
                          (inside[i] - region[path.target]) * outgoing);
        added += weight * delta;
        half_added += inside[i] * weight * delta;
        next[path.target][out] += weight * outgoing;
      }
      if (min_out <= 0)
        break; // Reject the entire step before publication.
      for (auto const& cell : m_geometry) {
        if (!cell.fluid.volume)
          continue;
        int const index = Index(cell.source);
        for (int q = 0; q < d3q19::ndir; ++q) {
          double const mass = next[index][q];
          LBM_TEST_CHECK(std::isfinite(mass) && mass > 0);
          control.Add(centers[index], Direction(q), -mass);
          after += mass;
          half_after += region[index] * mass;
          state[index][q] = mass / cell.fluid.volume;
          min_target = std::min(min_target, state[index][q] / Weight(q));
        }
      }
      torque = Dot(contact.torque, m_axis);
      relative_torque = Dot(relative.torque, m_axis);
      centroid_torque = Dot(control.torque, m_axis);
      mean_loss = Dot(averaging, m_axis);
      exchange_error = std::max(exchange_error, contact.Error(endpoints));
      for (int d = 0; d < 3; ++d) {
        peak_loss = std::max(peak_loss, std::abs(averaging[d]));
        peak_gap = std::max(peak_gap, std::abs(gap.torque[d]));
        peak_force_gap = std::max(peak_force_gap, std::abs(gap.force[d]));
        control.torque[d] -= averaging[d];
        relative.force[d] -= gap.force[d];
        relative.torque[d] -= gap.torque[d];
      }
      control_error = std::max(control_error, contact.Error(control));
      relative_error = std::max(relative_error, contact.Error(relative));
      mass_error =
          std::max(mass_error, std::abs(double(after - before - added)));
      half_error = std::max(
          half_error,
          std::abs(double(half_after - half_before + flux - half_added)));
      reference_error = std::max(
          reference_error,
          std::abs(double(half_after - half_before + flux - boundary)));
      peak_source = std::max(peak_source, std::abs(double(added)));
      cumulative += after - before;
      last_flux = double(flux);
      last_half = double(half_added);
      completed = step;
    }
    if (completed == iterations)
      for (double radius : {2., 2.5})
        kinematics.Probe(state, radius, label);
    if (completed > 0) {
      std::cout << "load rule=" << label << " torque=" << torque
                << " relative_torque=" << relative_torque
                << " centroid_torque=" << centroid_torque
                << " averaging=" << mean_loss << " peak_loss=" << peak_loss
                << " peak_gap=" << peak_gap
                << " peak_force_gap=" << peak_force_gap
                << " exchange_error=" << exchange_error
                << " relative_error=" << relative_error
                << " control_error=" << control_error << '\n';
      LBM_TEST_CHECK(std::max({exchange_error, relative_error, control_error}) <
                     1.e-10);
    }
    auto const& worst = m_paths[witness];
    std::cout << std::setprecision(16) << "study rule=" << label
              << " completed=" << completed << " min_out=" << min_out
              << " min_post=" << min_post
              << " min_target=" << (completed ? min_target : 0.)
              << " incident=" << worst_incident << " increment=" << worst_delta
              << " source_index=" << worst.source << " q=" << worst.q
              << " path=" << witness << " ma=" << peak_ma << " noneq=" << noneq
              << " mass_error=" << mass_error << " half_error=" << half_error
              << " reference_error=" << reference_error
              << " peak_source=" << peak_source << " cumulative=" << cumulative
              << " last_flux=" << last_flux << " last_half=" << last_half
              << " boundary=" << boundary << '\n';
    LBM_TEST_CHECK(mass_error < 1.e-10 && half_error < 1.e-10);
    if (rule == Rule::Rigid)
      LBM_TEST_CHECK(reference_error < 1.e-10 && peak_source < 1.e-10);
  }
}

} // namespace lbm3d::tests
#endif
