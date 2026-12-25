#ifndef LBM3D_TEST_INCIDENT_CONTRACT_H_
#define LBM3D_TEST_INCIDENT_CONTRACT_H_
#if LBM_ENABLE_TEST_HOOKS
#include <IncidentReturn.H>
#include <ReflectedLoadProbe.H>
#include <AMReX_Print.H>
#include <string>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>

namespace lbm3d::test {
using ReturnPlan = ibm::detail::WallReturn;
// Independent cubic J oracle. Split one outgoing direction between a local
// and a remote route. Unequal volumes make both centering and the momentum
// lift observable. No candidate pressure or stress corrections enter here.
inline void CheckJReturn() {
  using namespace ibm::detail::incident;
  Point const normal{.6, .8, 0.}, u{.08, -.06, .025};
  Point const impulse{.0016, -.0012, -.0003};
  constexpr double rho = 1.02;
  ibm::PostCollisionCellValues sample{};
  // A non-equilibrium sample with analytically prescribed moments.
  sample.populations[0] = rho;
  for (int d = 0; d < 3; ++d) {
    sample.populations[1 + 2 * d] = rho * (.05 + .5 * u[d]);
    sample.populations[2 + 2 * d] = rho * (.05 - .5 * u[d]);
    sample.populations[0] -= rho * .1;
  }
  Bin const bins[] = {{.29, 2, 2}, {.37, 4, 3}, {.13, 8, 4}, {.08, 16, 5}};
  ReturnPlan::Arrival links[] = {{1, 0}, {1, 1}, {3, 2}, {7, 3}, {15, 4}};
  int const offsets[] = {0, -1, 1, -2, 2};
  double const local[] = {.006, .019, .003}, remote[] = {.008, .004};
  ibm::RoutedMassView arrivals{offsets, local, remote, 5};
  double const incident[] = {.014, .019, .004, .003};
  double total = 0., weight[4]{}, excess[4]{};
  Point mean{}, body{}, slip{};
  for (int i = 0; i < 4; ++i) {
    auto const c = Velocity(bins[i].q);
    weight[i] = bins[i].volume / (i < 2 ? 18. : 36.);
    total += weight[i];
    double const z = -Dot(c, u);
    double const reference =
        rho * weight[i] *
        ((1. + 3. * z) * (1. - 1.5 * Dot(u, u)) + 4.5 * z * z * (1. + z));
    excess[i] = incident[i] - reference;
    for (int d = 0; d < 3; ++d) {
      mean[d] += weight[i] * c[d];
      body[d] -= 2. * incident[i] * c[d];
    }
  }
  for (int d = 0; d < 3; ++d) {
    mean[d] /= total;
    slip[d] = rho * u[d];
    for (int i = 0; i < 4; ++i)
      slip[d] -= (Velocity(bins[i].q)[d] - mean[d]) * excess[i] / total;
  }
  double const vn = Dot(slip, normal);
  for (int d = 0; d < 3; ++d)
    slip[d] -= normal[d] * vn;
  double delta[19]{};
  Point momentum{};
  for (int i = 0; i < 4; ++i) {
    int const q = bins[i].q;
    auto const c = Velocity(q);
    delta[q] = 6. * weight[i] * (Dot(c, slip) - Dot(mean, slip));
    for (int d = 0; d < 3; ++d)
      momentum[d] += c[d] * delta[q];
  }
  auto const site = Prepare(bins, 0, 4);
  auto const collected =
      Collect(site, bins, links, arrivals, 0, normal, sample);
  double out[18]{}, peak = 0.;
  ReturnPlan::IncidentError audit{};
  AMREX_ALWAYS_ASSERT(
      Reconstruct(site, bins, collected, out, 1., audit, impulse));
  for (int d = 0; d < 3; ++d)
    peak = std::max(peak, std::abs(body[d] - collected.body[d]));
  for (int q = 1; q < 19; ++q) {
    auto const c = Velocity(q);
    double const expected =
        delta[q] + (Dot(c, impulse) - Dot(c, momentum)) / (q <= 6 ? 6. : 12.);
    peak = std::max(peak, std::abs(expected - out[q - 1]));
  }
  AMREX_ALWAYS_ASSERT(peak < 1.e-13 && audit.change > 1.e-6);
  // One supported direction cancels exactly, even with two input routes.
  // A zero kinetic change alone cannot validate the receiver density.
  auto const single = Prepare(bins, 0, 1);
  for (double density : {1., -1., 0.}) {
    ibm::PostCollisionCellValues receiver{};
    receiver.populations[0] = density;
    auto const hit =
        Collect(single, bins, links, arrivals, 0, normal, receiver);
    ReturnPlan::IncidentError check{};
    bool const accepted =
        Reconstruct(single, bins, hit, out, 1., check, impulse);
    AMREX_ALWAYS_ASSERT(accepted == (density > 0.) && check.change == 0.);
  }
  amrex::Print() << "J_RETURN_CHECK error=" << peak << " invalid_rejected=2\n";
}

// Independent specular permutation for a five-direction half-space.
// Both tangential components are nonzero. Check the supported template and
// its minimum-norm compensation separately from the imposed wall traction.
inline void CheckSpecular() {
  CheckJReturn();
  using namespace ibm::detail::incident;
  double peak = 0.;
  for (int axis = 0; axis < 3; ++axis)
    for (double sign : {-1., 1.}) {
      Point n{}, t{};
      n[axis] = sign;
      t[(axis + 1) % 3] = .08;
      t[(axis + 2) % 3] = -.06;
      ibm::PostCollisionCellValues sample{};
      std::vector<Bin> bins;
      ReturnPlan::Arrival links[5]{};
      int indices[5]{};
      double masses[5]{};
      for (int q = 0; q < 19; ++q) {
        auto const c = Velocity(q);
        double const w =
            double(d3q19::weight_numerators[q]) / d3q19::weight_denominator;
        sample.populations[q] =
            Equilibrium(w, c[0], c[1], c[2], 1., t[0], t[1], t[2]);
        if (Dot(c, n) != -1.)
          continue;
        int const i = int(bins.size());
        links[i] = {d3q19::opposite[q], i};
        indices[i] = i;
        masses[i] = (i + 1) * .001;
        bins.push_back({.125, q, i + 1});
      }
      AMREX_ALWAYS_ASSERT(bins.size() == 5);
      {
        auto const site = Prepare(bins.data(), 0, 5);
        auto const incident =
            Collect(site, bins.data(), links, {indices, masses, nullptr, 5}, 0,
                    n, sample);
        double out[18]{}, expected[18]{};
        ReturnPlan::IncidentError error{};
        AMREX_ALWAYS_ASSERT(Reconstruct(site, bins.data(), incident, out, 1.,
                                        error, Tangent(incident.body, n)));
        for (int i = 0; i < 5; ++i)
          for (int j = 0; j < 5; ++j) {
            auto const a = Velocity(bins[i].q), b = Velocity(bins[j].q);
            if (a[0] + b[0] == -2 * n[0] && a[1] + b[1] == -2 * n[1] &&
                a[2] + b[2] == -2 * n[2])
              expected[bins[i].q - 1] = masses[j] - masses[i];
          }
        for (int k = 0; k < 18; ++k) {
          peak = std::max(peak, std::abs(expected[k] - out[k]));
        }
      }
    }
  // J has a known cubic discrepancy for two nonzero tangential components.
  AMREX_ALWAYS_ASSERT(std::abs(peak - 1.e-5) < 1.e-13);
  amrex::Print() << "J_PLANE error=" << peak << '\n';
}

inline void CheckPressureResponse() {
  using namespace ibm::detail;
  ReturnPlan::Job j{};
  j.distance = 1.125;
  j.normal = {0., 1., 0.};
  ibm::PostCollisionCellValues samples[2]{};
  samples[0].populations[0] = 1.;
  EbWallParameters parameters{};
  parameters.pge = true;
  for (double g : {-1.e-4, 0., 1.e-4}) {
    samples[1].populations[0] = 1. + 3. * g;
    double u[] = {.1, 0., 0.};
    double const halo[] = {samples[1].populations[0]};
    for (int slot : {1, -1}) {
      WallGradient term{slot, {1., 0., 0.}};
      auto const f =
          EvaluatePge(j, u, samples, halo, .000096, parameters, &term, 0, 1);
      double const expected = g > 0. ? 5.68192006371e-5 : 4.13919776150e-5;
      AMREX_ALWAYS_ASSERT(std::abs(f.magnitude - expected) < 1.e-11 &&
                          f.root < 1.e-10 && std::abs(f.gradient - g) < 1.e-14);
    }
    u[0] = 0.;
    AMREX_ALWAYS_ASSERT(
        EvaluatePge(j, u, samples, halo, .000096, parameters, nullptr, 0, 0)
            .magnitude == 0.);
  }
}
class ReturnTiming {
  using Clock = std::chrono::steady_clock;
  inline static thread_local ReturnTiming* active = nullptr;
  std::vector<cudaEvent_t> events;
  int steps = 0, warmup = 0, cursor = 0;
  Clock::time_point start{}, stop{};
  static void Stamp(bool end) {
    auto& s = *active;
    AMREX_ALWAYS_ASSERT(s.cursor < s.steps);
    if (s.cursor >= s.warmup) {
      if (!end && s.cursor == s.warmup)
        s.start = Clock::now();
      auto e = s.events[2 * (s.cursor - s.warmup) + int(end)];
      AMREX_ALWAYS_ASSERT(cudaEventRecord(e, amrex::Gpu::gpuStream()) ==
                          cudaSuccess);
      if (end && s.cursor + 1 == s.steps)
        s.stop = Clock::now();
    }
    s.cursor += int(end);
  }

public:
  void Start(int count, int skip) {
    AMREX_ALWAYS_ASSERT(!active && skip > 0 && count > skip && count <= 8192 &&
                        amrex::ParallelDescriptor::NProcs() == 1);
    steps = count;
    warmup = skip;
    events.resize(2 * (count - skip));
    for (auto& e : events)
      AMREX_ALWAYS_ASSERT(cudaEventCreate(&e) == cudaSuccess);
    active = this;
    return_timing = Stamp;
  }
  void Finish() {
    if (!steps)
      return;
    AMREX_ALWAYS_ASSERT(cursor == steps &&
                        cudaEventSynchronize(events.back()) == cudaSuccess);
    return_timing = nullptr;
    active = nullptr;
    std::vector<float> times;
    double total = 0.;
    for (int i = 0; i < steps - warmup; ++i) {
      float ms = 0.;
      AMREX_ALWAYS_ASSERT(
          cudaEventElapsedTime(&ms, events[2 * i], events[2 * i + 1]) ==
          cudaSuccess);
      times.push_back(ms);
      total += ms;
    }
    for (auto& e : events)
      AMREX_ALWAYS_ASSERT(cudaEventDestroy(e) == cudaSuccess);
    std::sort(times.begin(), times.end());
    amrex::Print() << "RETURN_TIMING warmup=" << warmup
                   << " samples=" << times.size()
                   << " mean_us=" << 1000 * total / times.size()
                   << " median_us=" << 1000 * times[times.size() / 2]
                   << " p95_us=" << 1000 * times[95 * times.size() / 100]
                   << " window_s="
                   << std::chrono::duration<double>(stop - start).count()
                   << '\n';
  }
};
} // namespace lbm3d::test
#endif
#endif
