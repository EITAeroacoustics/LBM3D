#ifndef LBM3D_CASE_REGION_H_
#define LBM3D_CASE_REGION_H_
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace lbm3d {
struct RigidRotation {
  using Point = std::array<double, 3>;
  Point center{};
  Point axis{1., 0., 0.};
  double rotation_rate = 0.; // revolutions per dimensionless time
  enum class Direction { Clockwise, Counterclockwise };
  Direction direction = Direction::Counterclockwise;
  double initial_angle_deg = 0.;
  double AngularSpeed() const {
    double const omega = 2 * std::acos(-1.) * rotation_rate;
    if (!std::isfinite(omega) || rotation_rate < 0)
      throw std::invalid_argument(
          "rotation_rate must be finite and nonnegative");
    return direction == Direction::Clockwise ? -omega : omega;
  }
  double Angle(double time) const {
    double const angle =
        initial_angle_deg * (std::acos(-1.) / 180.) + time * AngularSpeed();
    if (!std::isfinite(angle))
      throw std::invalid_argument("Invalid rotation phase or time");
    return angle;
  }
  Point Transform(Point const& reference, double time) const;
  Point Velocity(Point const& position) const;
};

enum class VelocityFrame { Unknown, InertialAbsolute, CorrectedRelative };

// Loaded by the owning case reader, independent of output intervals and MPI.
// All distances and times use the case units. The motion and the wall field
// may belong to different levels. Positive IDs are physical, zero is fixed.
struct CaseRegion {
  int id = -1, motion_level = -1, field_level = -1;
  std::string body;
  RigidRotation motion;
  double motion_dt = NAN;
  std::string facet_identity, support_identity;
  // Physical moments delivered by the owner, after all force corrections.
  VelocityFrame velocity = VelocityFrame::Unknown;

  // Called once by readers storing signed increments in interface steps.
  void SetIncrement(double turns, double radians_per_step, double dt) {
    if (!(dt > 0.) || !std::isfinite(dt) || !std::isfinite(turns) ||
        !std::isfinite(radians_per_step))
      throw std::invalid_argument("invalid case rotation increment for " +
                                  body);
    motion_dt = dt;
    motion.initial_angle_deg = 360. * turns;
    motion.rotation_rate =
        std::abs(radians_per_step) / dt / (2. * std::acos(-1.));
    motion.direction = radians_per_step < 0
                           ? RigidRotation::Direction::Clockwise
                           : RigidRotation::Direction::Counterclockwise;
  }

  void ValidateClock(int coarse_step, double coarse_dt, int step, double dt,
                     double time, double phase) const {
    Validate(coarse_dt);
    if (coarse_step < 0 || step != coarse_step * (1LL << field_level) ||
        !(dt > 0.) || dt != std::ldexp(coarse_dt, -field_level) ||
        time != coarse_step * coarse_dt || !std::isfinite(time) ||
        phase != motion.Angle(time))
      throw std::invalid_argument("inconsistent clock or end phase body=" +
                                  body + " region=" + std::to_string(id) +
                                  " level=" + std::to_string(field_level));
  }

  void Validate(double coarse_dt) const {
    auto fail = [&](char const* detail) {
      throw std::invalid_argument(
          "body=" + body + " region=" + std::to_string(id) +
          " level=" + std::to_string(field_level) + " " + detail);
    };
    if (id <= 0 || body.empty() || motion_level < 0 || motion_level > 30 ||
        field_level < 0 || field_level > 30)
      fail("invalid region identity or level");
    auto dt = std::ldexp(coarse_dt, -motion_level);
    if (!(dt > 0.) || !std::isfinite(dt) || !(motion_dt > 0.) ||
        !std::isfinite(motion_dt) ||
        std::abs(dt - motion_dt) >
            64 * std::numeric_limits<double>::epsilon() * dt)
      fail("inconsistent motion time step");
    for (double v : motion.center)
      if (!std::isfinite(v))
        fail("invalid origin");
    double n = std::hypot(motion.axis[0], motion.axis[1], motion.axis[2]);
    if (!std::isfinite(n) || std::abs(n - 1.) > 1.e-12 ||
        !(motion.rotation_rate >= 0.) ||
        !std::isfinite(motion.initial_angle_deg) ||
        !std::isfinite(2. * std::acos(-1.) * motion.rotation_rate))
      fail("invalid motion");
  }
};

inline void ValidateCaseRegions(std::vector<CaseRegion> const& regions,
                                double dt) {
  for (auto it = regions.begin(); it != regions.end(); ++it) {
    it->Validate(dt);
    for (auto p = regions.begin(); p != it; ++p)
      if (it->id == p->id || it->body == p->body)
        throw std::invalid_argument("ambiguous body=" + it->body +
                                    " region=" + std::to_string(it->id));
  }
}
} // namespace lbm3d
#endif
