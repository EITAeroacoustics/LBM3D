#ifndef LBM3D_TESTS_WALL_KINEMATICS_H_
#define LBM3D_TESTS_WALL_KINEMATICS_H_

#include "WallReplay.H"

namespace lbm3d::tests {

// Research diagnostic, not a feedback boundary condition. Do not supply
// the imposed wall speed to the fluid-side extrapolation.
struct WallReplay::Kinematics {
  WallReplay const& wall;
  std::vector<Point> const& centers;
  double omega;

  Point Velocity(Point const& arm) const {
    return WallVelocity(arm, {}, wall.m_axis, omega);
  }

  void Geometry() const {
    std::vector<Point> centroid(wall.m_columns.size());
    double area = 0, face2 = 0;
    for (auto const& [key, facet] : wall.m_facets) {
      for (auto const& [q, index] : facet.columns)
        centroid[index] = facet.center;
      double const normal = Dot(Velocity(facet.center), facet.normal);
      face2 += facet.area * normal * normal;
      area += facet.area;
    }
    double weight = 0, contact2 = 0, offset2 = 0, tilt2 = 0, covariance = 0;
    for (std::size_t i = 0; i < wall.m_paths.size(); ++i) {
      auto const& path = wall.m_paths[i];
      auto const& event = wall.m_contacts[i];
      for (int slot : {event.first, event.second}) {
        if (slot < 0)
          continue;
        auto const& normal = wall.m_columns[slot].normal;
        auto const& center = centroid[slot];
        Point offset{}, tilt{};
        double const radius = std::sqrt(Dot(center, center));
        for (int d = 0; d < 3; ++d) {
          offset[d] = event.arm[d] - center[d];
          tilt[d] = normal[d] + center[d] / radius;
        }
        double const total = Dot(Velocity(event.arm), normal);
        double const angle = Dot(Velocity(center), tilt);
        double const displacement = Dot(Velocity(offset), normal);
        LBM_TEST_CHECK(std::abs(total - angle - displacement) < 1.e-13);
        double const scale =
            Weight(path.q) * path.volume * (event.second < 0 ? 1. : 0.5);
        weight += scale;
        contact2 += scale * total * total;
        offset2 += scale * displacement * displacement;
        tilt2 += scale * angle * angle;
        covariance += scale * angle * displacement;
      }
    }
    LBM_TEST_CHECK(area > 0 && weight > 0);
    std::cout << std::setprecision(16) << "kinematics area=" << area
              << " face_rms=" << std::sqrt(face2 / area)
              << " contact_rms=" << std::sqrt(contact2 / weight)
              << " offset_rms=" << std::sqrt(offset2 / weight)
              << " tilt_rms=" << std::sqrt(tilt2 / weight)
              << " cross_term=" << 2 * covariance / weight << '\n';
  }

  // One-sided volume-weighted affine fit on an exterior half ball.
  // Verify every row reproduces the four basis functions at the wall.
  void Probe(std::vector<Field> const& state, double radius,
             char const* rule) const {
    using Basis = std::array<double, 4>;
    struct Sample {
      Basis basis;
      int index;
      double weight;
    };
    std::vector<Point> speed(cells);
    for (auto const& cell : wall.m_geometry) {
      if (!cell.fluid.volume)
        continue;
      int const index = Index(cell.source);
      auto const moments =
          ComputeMoments(state[index].data(), d3q19::cx, d3q19::cy, d3q19::cz);
      speed[index] = {moments.ux, moments.uy, moments.uz};
    }
    double area = 0, normal2 = 0, relative2 = 0, slip2 = 0, defect = 0,
           gain = 0;
    std::vector<Sample> samples;
    for (auto const& [key, facet] : wall.m_facets) {
      samples.clear();
      amrex::Array2D<double, 0, 3, 0, 3, amrex::Order::C> gram{};
      for (auto const& cell : wall.m_geometry) {
        double const volume = cell.fluid.volume;
        if (!volume)
          continue;
        int const index = Index(cell.source);
        Point offset{};
        for (int d = 0; d < 3; ++d)
          offset[d] = centers[index][d] - facet.center[d];
        double const distance2 = Dot(offset, offset);
        if (Dot(offset, facet.normal) >= 0 || distance2 > radius * radius)
          continue;
        double const weight = volume / (1. + distance2);
        Basis const basis{1., offset[0], offset[1], offset[2]};
        samples.push_back({basis, index, weight});
        for (int i = 0; i < 4; ++i)
          for (int j = 0; j < 4; ++j)
            gram(i, j) += weight * basis[i] * basis[j];
      }
      LBM_TEST_CHECK(samples.size() >= 4);
      amrex::LUSolver<4, double> const solve(gram);
      Basis coefficients{}, unit{1., 0., 0., 0.}, check{};
      solve(coefficients.data(), unit.data());
      Point fit{};
      double amplification = 0;
      for (auto const& sample : samples) {
        double factor = 0;
        for (int i = 0; i < 4; ++i)
          factor += sample.weight * coefficients[i] * sample.basis[i];
        for (int i = 0; i < 4; ++i)
          check[i] += factor * sample.basis[i];
        amplification += std::abs(factor);
        for (int d = 0; d < 3; ++d)
          fit[d] += factor * speed[sample.index][d];
      }
      gain = std::max(gain, amplification);
      for (int i = 0; i < 4; ++i)
        defect = std::max(defect, std::abs(check[i] - unit[i]));
      double const normal = Dot(fit, facet.normal);
      auto const prescribed = Velocity(facet.center);
      for (int d = 0; d < 3; ++d)
        fit[d] -= prescribed[d];
      double const relative = Dot(fit, facet.normal);
      for (int d = 0; d < 3; ++d)
        fit[d] -= relative * facet.normal[d];
      normal2 += facet.area * normal * normal;
      relative2 += facet.area * relative * relative;
      slip2 += facet.area * Dot(fit, fit);
      area += facet.area;
    }
    LBM_TEST_CHECK(defect < 1.e-10);
    std::cout << "probe rule=" << rule << " radius=" << radius
              << " normal=" << std::sqrt(normal2 / area)
              << " relative=" << std::sqrt(relative2 / area)
              << " slip=" << std::sqrt(slip2 / area) << " affine=" << defect
              << " gain=" << gain << '\n';
  }
};
} // namespace lbm3d::tests
#endif
