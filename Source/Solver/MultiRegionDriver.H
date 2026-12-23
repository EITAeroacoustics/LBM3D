#ifndef LBM3D_MULTI_REGION_DRIVER_H_
#define LBM3D_MULTI_REGION_DRIVER_H_

#include <LBM3D.H>
#include <CaseRegion.H>
#include <functional>
#include <string>
#include <stdexcept>
#include <vector>

namespace lbm3d {

struct RegionStep {
  std::string name;
  LBM3D* level;
  RigidRotation motion{};
  PopulationStepCorrection* correction = nullptr;
  // The stationary region has ID zero. Every moving region needs a positive ID.
  int id = -1, field_level = 0;
  VelocityFrame velocity = VelocityFrame::Unknown;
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
    int id = -1, field_level = 0;
    VelocityFrame velocity = VelocityFrame::Unknown;
  };
  using Observer = std::function<void(std::vector<State> const&)>;
  explicit MultiRegionDriver(std::vector<RegionStep> regions);
  MultiRegionDriver(MultiRegionDriver const&) = delete;
  MultiRegionDriver& operator=(MultiRegionDriver const&) = delete;
  // Enable each observer on all ranks in the active communicator or none.
  // Complete all communication inside an observer before returning or
  // throwing. Either observer failing leaves the driver unusable on all ranks.
  void Advance(Observer const& read_old = {}, Observer const& publish = {});
  // Borrow only while synchronized. Reject an incomplete advance or stale
  // field rather than returning a previous sample.
  State const& RequireRegion(CaseRegion const&, int coarse_step,
                             double coarse_dt) const;
  // Collective callers must use this only at a completed publication boundary.
  std::vector<State> const& SynchronizedStates() const {
    if (!m_ready && !m_publishing)
      throw std::logic_error("incomplete region advance");
    return m_states;
  }
  int Step() const { return m_step; }
  double Time() const { return m_step * m_dt; }

private:
  std::vector<State> m_states;
  std::vector<double> m_next_angles;
  std::vector<RegionStep> m_regions;
  int m_step;
  double m_dt;
  bool m_ready = true, m_publishing = false;
};
} // namespace lbm3d
#endif
