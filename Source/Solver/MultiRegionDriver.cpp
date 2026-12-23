#include "MultiRegionDriver.H"
#include <CollectiveCallback.H>
#include <AMReX_ParallelContext.H>
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>

namespace lbm3d {
namespace {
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
  m_next_angles.reserve(m_regions.size());
  std::sort(m_regions.begin(), m_regions.end(),
            [](auto const& a, auto const& b) { return a.name < b.name; });
  std::set<LBM3D*> levels;
  std::set<PopulationStepCorrection*> corrections;
  bool stationary = false;
  std::set<int> ids;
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
    if ((name == "stationary" ? region.id != 0 : region.id <= 0) ||
        !ids.insert(region.id).second || region.field_level < 0 ||
        region.field_level > 30)
      throw std::invalid_argument("Invalid or duplicate physical region: " +
                                  name);
    m_states.push_back({name, &level, motion, motion.Angle(Time()), region.id,
                        region.field_level, region.velocity});
  }
  if (!stationary)
    throw std::invalid_argument("Missing stationary background region");
}

MultiRegionDriver::State const&
MultiRegionDriver::RequireRegion(CaseRegion const& expected, int step,
                                 double dt) const {
  auto fail = [&](char const* message) {
    throw std::runtime_error(
        "body=" + expected.body + " region=" + std::to_string(expected.id) +
        " level=" + std::to_string(expected.field_level) + " " + message);
  };
  auto it =
      std::find_if(m_states.begin(), m_states.end(),
                   [&](auto const& state) { return state.id == expected.id; });
  if (it == m_states.end() || it->name != expected.body ||
      it->field_level != expected.field_level)
    fail("missing synchronized field");
  auto const& field = *it->level;
  if ((!m_ready && !m_publishing) || field.Step() != m_step)
    fail("incomplete region step");
  expected.ValidateClock(step, dt, field.Step(), field.TimeStep(), field.Time(),
                         it->angle);
  if (it->velocity != VelocityFrame::InertialAbsolute &&
      it->velocity != VelocityFrame::CorrectedRelative)
    fail("unknown or uncorrected velocity frame");
  if (it->motion.center != expected.motion.center ||
      it->motion.axis != expected.motion.axis ||
      it->motion.AngularSpeed() != expected.motion.AngularSpeed() ||
      it->motion.initial_angle_deg != expected.motion.initial_angle_deg)
    fail("case motion or end phase mismatch");
  return *it;
}

void MultiRegionDriver::Advance(Observer const& read_old,
                                Observer const& publish) {
  if (!m_ready || m_step == std::numeric_limits<int>::max())
    throw std::logic_error("Cannot resume incomplete or exhausted region step");
  m_next_angles.clear();
  for (auto const& state : m_states) {
    if (state.level->Step() != m_step)
      throw std::logic_error("Region advanced outside driver: " + state.name);
    m_next_angles.push_back(state.motion.Angle((m_step + 1) * m_dt));
  }
  m_ready = false;
  // The old-state phase completes for ALL interfaces before the first AA write.
  if (read_old)
    detail::CollectiveCallback(amrex::ParallelContext::CommunicatorSub(),
                               "MultiRegionDriver read_old", m_step,
                               [&] { read_old(m_states); });
  for (auto const& region : m_regions)
    region.level->AdvanceOneStep(region.correction);
  ++m_step;
  for (std::size_t i = 0; i < m_states.size(); ++i)
    m_states[i].angle = m_next_angles[i];
  if (publish) {
    m_publishing = true;
    try {
      detail::CollectiveCallback(amrex::ParallelContext::CommunicatorSub(),
                                 "MultiRegionDriver publish", m_step,
                                 [&] { publish(m_states); });
    } catch (...) {
      m_publishing = false;
      throw;
    }
    m_publishing = false;
  }
  m_ready = true;
}
} // namespace lbm3d
