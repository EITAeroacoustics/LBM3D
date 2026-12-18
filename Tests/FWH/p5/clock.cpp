#include <CaseRegion.H>
#include <cassert>
#include <iostream>
using namespace lbm3d;
int main() {
  int rejected = 0;
  auto reject = [&](auto f) {
    try {
      f();
    } catch (std::invalid_argument const&) {
      ++rejected;
      return;
    }
    throw std::runtime_error("invalid case region accepted");
  };
  CaseRegion a;
  a.id = 2;
  a.body = "rotor_2";
  a.motion.center = {32., 24., 24.};
  a.motion_level = 1;
  a.field_level = 2;
  a.SetIncrement(.0625, .001, 1.);
  auto b = a;
  b.id = 7;
  b.body = "rotor_7";
  b.motion.center[1] = 72.;
  b.SetIncrement(.125, -.0015, 1.);
  ValidateCaseRegions({b, a}, 2.);
  assert(std::abs(b.motion.AngularSpeed() + .0015) < 1e-17);
  assert(std::abs(a.motion.AngularSpeed() - .001) < 1e-17);
  for (int i : {0, 1, 4, 1000000, 100000000}) {
    double time = i * 2.;
    double phase = b.motion.Angle(time);
    b.ValidateClock(i, 2., 4 * i, .5, time, phase);
    assert(std::abs(phase - (std::acos(-1.) * .25 - .0015 * time)) < 1e-9);
    reject([&] { b.ValidateClock(i, 2., 4 * i, .5, time, phase + .00075); });
  }
  auto bad = [&](auto mutate) {
    auto c = b;
    mutate(c);
    reject([&] { ValidateCaseRegions({a, c}, 2.); });
  };
  bad([](auto& r) { r.id = 2; });
  bad([](auto& r) { r.body = "rotor_2"; });
  bad([](auto& r) { r.motion.center[1] = NAN; });
  bad([](auto& r) { r.motion.axis = {0., 0., 0.}; });
  bad([](auto& r) { r.motion.rotation_rate = INFINITY; });
  bad([](auto& r) { r.motion_dt = .5; });
  bad([](auto& r) { r.field_level = 31; });
  for (double dt : {2., 1.e-18, 1.e-100, 1.e-300}) {
    b.SetIncrement(.125, -.0015, dt / 2.);
    double t = 2 * dt, phase = b.motion.Angle(t);
    b.ValidateClock(2, dt, 8, dt / 4., t, phase);
    reject([&] { b.ValidateClock(2, dt, 7, dt / 4., t, phase); });
    reject([&] { b.ValidateClock(2, dt, 8, dt / 2., t, phase); });
    reject([&] { b.ValidateClock(2, dt, 8, dt / 4., t * .5, phase); });
  }
  std::cout << "PASS motion and clock, rejected=" << rejected << "\n";
}
