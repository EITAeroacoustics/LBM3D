#ifndef LBM3D_TEST_VELOCITY_OBSERVER_H_
#define LBM3D_TEST_VELOCITY_OBSERVER_H_

#include <StepObserver.H>

#include <AMReX_IntVect.H>
#include <AMReX_REAL.H>
#include <array>

namespace lbm3d::test {

// Test-only witness for one fluid cell in a fixed layout. The application
// validates the requested level and fluid mask before allocating AA storage.
class VelocityObserver final : public StepObserver {
public:
  VelocityObserver(int level, amrex::IntVect cell)
      : m_level(level), m_cell(cell) {}

  void Initialize(Levels const& levels) override;
  void AfterStep(Levels const& levels) override;
  void BeforeCheckpoint(Levels const& levels) override;
  void Finish(Levels const& levels) override;

  // The standalone installed consumer checks the value on the I/O rank.
  std::array<amrex::Real, 3> const& RootVelocity() const { return m_velocity; }

private:
  void Sample(Levels const& levels);
  int m_level;
  amrex::IntVect m_cell;
  int m_box = -1;
  int m_owner = -1;
  std::array<amrex::Real, 3> m_velocity{};
};

} // namespace lbm3d::test

#endif
