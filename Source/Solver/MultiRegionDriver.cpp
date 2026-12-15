#include "MultiRegionDriver.H"
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>

namespace lbm3d {
namespace {
constexpr double pi = 3.14159265358979323846;
using Point = RigidRotation::Point;
Point Unit(Point axis) {
  double const length = std::hypot(axis[0], axis[1], axis[2]);
  if (!(length > 0) || !std::isfinite(length))
    throw std::invalid_argument("Rotation axis must be finite and nonzero");
  for (auto& value : axis)
    value /= length;
  return axis;
}
Point Cross(Point const& a, Point const& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}
} // namespace

double RigidRotation::AngularSpeed() const {
  double const omega = 2 * pi * rotation_rate;
  if (!std::isfinite(omega) || rotation_rate < 0)
    throw std::invalid_argument("rotation_rate must be finite and nonnegative");
  return direction == Direction::Clockwise ? -omega : omega;
}
double RigidRotation::Angle(double time) const {
  double const angle = initial_angle_deg * (pi / 180.) + time * AngularSpeed();
  if (!std::isfinite(angle))
    throw std::invalid_argument("Invalid rotation phase or time");
  return angle;
}
RigidRotation::Point RigidRotation::Transform(Point const& reference,
                                              double time) const {
  auto const n = Unit(axis);
  double const theta = Angle(time);
  Point r = reference;
  for (int d = 0; d < 3; ++d)
    r[d] -= center[d];
  auto const tangent = Cross(n, r);
  double const projection = n[0] * r[0] + n[1] * r[1] + n[2] * r[2];
  double const c = std::cos(theta), s = std::sin(theta);
  for (int d = 0; d < 3; ++d)
    r[d] = center[d] + c * r[d] + s * tangent[d] + (1 - c) * projection * n[d];
  return r;
}
RigidRotation::Point RigidRotation::Velocity(Point const& position) const {
  Point r = position;
  for (int d = 0; d < 3; ++d)
    r[d] -= center[d];
  auto velocity = Cross(Unit(axis), r);
  double const omega = AngularSpeed();
  for (auto& u : velocity)
    u *= omega;
  return velocity;
}

MultiRegionDriver::MultiRegionDriver(std::vector<RegionStep> regions)
    : m_regions(std::move(regions)), m_step(0), m_dt(0) {
  std::sort(m_regions.begin(), m_regions.end(),
            [](auto const& a, auto const& b) { return a.name < b.name; });
  std::set<LBM3D*> levels;
  std::set<PopulationStepCorrection*> corrections;
  bool stationary = false;
  for (auto const& region : m_regions) {
    auto const& name = region.name;
    if (name.empty() || name.front() < 'a' || name.front() > 'z' ||
        name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") !=
            std::string::npos ||
        (!m_states.empty() && name == m_states.back().name))
      throw std::invalid_argument("Invalid or duplicate region name: " + name);
    if (!region.level || !levels.insert(region.level).second ||
        (region.correction && !corrections.insert(region.correction).second))
      throw std::invalid_argument(
          "Each region needs an independent state and correction: " + name);
    auto const& level = *region.level;
    if (m_states.empty()) {
      m_step = level.Step();
      m_dt = level.TimeStep();
    }
    if (level.Step() != m_step || level.TimeStep() != m_dt || !(m_dt > 0.) ||
        !std::isfinite(m_dt))
      throw std::invalid_argument("Region clocks must agree: " + name);
    auto const& motion = region.motion;
    Unit(motion.axis);
    for (auto x : motion.center)
      if (!std::isfinite(x))
        throw std::invalid_argument("Invalid rotation center: " + name);
    if (name == "stationary") {
      stationary = true;
      if (motion.rotation_rate != 0 || motion.initial_angle_deg != 0)
        throw std::invalid_argument("stationary cannot rotate");
    }
    m_states.push_back({name, &level, motion, motion.Angle(Time())});
  }
  if (!stationary)
    throw std::invalid_argument("Missing stationary background region");
}

void MultiRegionDriver::Advance(Observer const& read_old,
                                Observer const& publish) {
  if (!m_ready || m_step == std::numeric_limits<int>::max())
    throw std::logic_error("Cannot resume incomplete or exhausted region step");
  for (auto const& state : m_states) {
    if (state.level->Step() != m_step)
      throw std::logic_error("Region advanced outside driver: " + state.name);
    state.motion.Angle((m_step + 1) * m_dt);
  }
  m_ready = false;
  // The old-state phase completes for ALL interfaces before the first AA write.
  if (read_old)
    read_old(m_states);
  for (auto const& region : m_regions)
    region.level->AdvanceOneStep(region.correction);
  ++m_step;
  for (auto& state : m_states)
    state.angle = state.motion.Angle(Time());
  if (publish)
    publish(m_states);
  m_ready = true;
}
} // namespace lbm3d
