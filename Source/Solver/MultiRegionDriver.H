#ifndef LBM3D_MULTI_REGION_DRIVER_H_
#define LBM3D_MULTI_REGION_DRIVER_H_

#include <LBM3D.H>
#include <array>
#include <functional>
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
  double AngularSpeed() const;
  double Angle(double time) const;
  Point Transform(Point const& reference, double time) const;
  Point Velocity(Point const& position) const;
};

struct RegionStep {
  std::string name;
  LBM3D* level;
  RigidRotation motion{};
  PopulationStepCorrection* correction = nullptr;
};

// Caller owns initialized levels and corrections for the entire run. All
// ranks supply identical region definitions, including ranks with no boxes.
// This schedule coordinates independent states. It supplies no sliding flux.
class MultiRegionDriver {
public:
  struct State {
    std::string name;
    LBM3D const* level;
    RigidRotation motion;
    double angle; // unwrapped, rad
  };
  using Observer = std::function<void(std::vector<State> const&)>;
  explicit MultiRegionDriver(std::vector<RegionStep> regions);
  MultiRegionDriver(MultiRegionDriver const&) = delete;
  MultiRegionDriver& operator=(MultiRegionDriver const&) = delete;
  void Advance(Observer const& read_old = {}, Observer const& publish = {});
  int Step() const { return m_step; }
  double Time() const { return m_step * m_dt; }

private:
  std::vector<State> m_states;
  std::vector<RegionStep> m_regions;
  int m_step;
  double m_dt;
  bool m_ready = true;
};
} // namespace lbm3d
#endif
