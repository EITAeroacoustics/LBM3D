#include "WallReturn.H"
#include "ReflectedLoadProbe.H"
#include "IncidentReturn.H"
#include "PressurePlan.H"
#include <iomanip>
#include <GridQuery.H>
#include <WallLaw.H>
#include <AMReX_Print.H>
#include <AMReX_Reduce.H>
#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <tuple>

namespace lbm3d::ibm::detail {
namespace {
using Cell = case_io::CellIndex;
struct Share {
  Cell patch, source;
  double weight;
};
namespace pd = amrex::ParallelDescriptor;
using Candidate = WallReturn::Candidate;

std::map<Cell, Candidate> SelectPatches(RankedRecords<Candidate> choices) {
  std::vector<Candidate> sent;
  auto const to = GroupByRank(std::move(choices), sent);
  auto const from = ReceiveOffsets(to, "Too many wall return candidates");
  std::map<Cell, Candidate> selected;
  auto const proposals = ExchangePayload(sent, to, from);
  for (auto const& proposal : proposals) {
    auto [it, added] = selected.try_emplace(proposal.source, proposal);
    auto& best = it->second;
    if (!added && std::tie(proposal.cost, proposal.patch) <
                      std::tie(best.cost, best.patch))
      best = proposal;
  }
  return selected;
}

std::map<Cell, double> DistributeArea(RankedRecords<Share> shares,
                                      std::map<Cell, double> const& area_dt) {
  std::vector<Share> work;
  auto const to = GroupByRank(std::move(shares), work);
  auto const from = ReceiveOffsets(to, "Too many wall return weights");
  auto const received = ExchangePayload(work, to, from);
  std::map<Cell, double> total;
  {
    // Sum in global source order even when a patch straddles MPI ownership.
    auto ordered = received;
    std::sort(ordered.begin(), ordered.end(),
              [](auto const& a, auto const& b) { return a.source < b.source; });
    for (auto const& v : ordered)
      total[v.patch] += v.weight;
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(total.size() == area_dt.size(),
                                   "An EB2 patch has no incident support.");
  std::vector<double> factors;
  factors.reserve(received.size());
  for (auto const& v : received)
    factors.push_back(area_dt.at(v.patch) * (v.weight / total.at(v.patch)));
  auto const weights = ExchangePayload(factors, from, to);
  std::map<Cell, double> area;
  for (std::size_t i = 0; i < work.size(); ++i)
    area.emplace(work[i].source, weights[i]);
  return area;
}
} // namespace

WallReturn::WallReturn(EbWallParameters settings) : parameters(settings) {
  if (parameters.pge)
    pressure = std::make_unique<PressurePlan>();
}
WallReturn::~WallReturn() = default;

void WallReturn::Define(RankedRecords<Candidate> choices,
                        std::vector<case_io::EbBlock> const& blocks,
                        amrex::BoxArray const& boxes,
                        amrex::DistributionMapping const& mapping, double h,
                        std::map<Cell, int>& slots,
                        std::vector<SurfelBoxData> const& fluid) {
  double accounted = 0, reference = 0;
  // Release the wall assignment tables before building the pressure halo.
  {
    auto const selected = SelectPatches(std::move(choices));
    std::map<Cell, double> area_dt;
    RankedRecords<Share> shares;
    grid::CellLookup lookup(boxes);
    for (auto const& box : blocks) {
      for (auto const& p : box.boundaries)
        area_dt.emplace(p.cell, p.area * h);
      for (auto const& c : box.sources) {
        // Weight by the incident quadrature volume. A column on a flat
        // wall splits into alpha and 1-alpha. A zero-hit cell gets no force.
        double weight = 0;
        for (int q = 1; q < d3q19::ndir; ++q)
          weight += d3q19::weight_numerators[q] *
                    c.directions[q].impulse_support.volume;
        if (weight == 0)
          continue;
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            selected.contains(c.source),
            "An incident source has no connected wall patch.");
        auto const& patch = selected.at(c.source).patch;
        shares.emplace_back(lookup.Owner(patch, mapping),
                            Share{patch, c.source, weight});
      }
    }
    auto const area = DistributeArea(std::move(shares), area_dt);
    // Plan can expand each source into two jobs with 18 directions each.
    AMREX_ALWAYS_ASSERT(pending.empty() &&
                        area.size() <=
                            std::size_t(std::numeric_limits<int>::max() / 36));
    for (auto const& [cell, value] : area) {
      auto const& p = selected.at(cell);
      Job job{};
      job.cell = cell;
      job.patch = p.patch;
      job.normal = p.normal;
      job.radius = p.center;
      job.area_dt = value;
      job.distance = p.distance;
      AMREX_ALWAYS_ASSERT(value > 0 &&
                          slots.size() <
                              std::size_t(std::numeric_limits<int>::max() / 3));
      job.donor = slots.try_emplace(p.donor, int(slots.size())).first->second;
      pending.push_back(job);
      donors.push_back(p.donor);
      accounted += value / h;
    }
    for (auto const& [c, ah] : area_dt)
      reference += ah / h;
  }
  if (pressure)
    pressure->Define(pending, blocks, fluid, boxes, mapping, h);
  amrex::Long count = pending.size();
  pd::ReduceLongSum(count);
  pd::ReduceRealSum(accounted);
  pd::ReduceRealSum(reference);
  AMREX_ALWAYS_ASSERT(std::abs(accounted - reference) < 1.e-11 * reference);
  amrex::Print() << "WALL_RETURN sources=" << count << " area=" << accounted
                 << " eb_area=" << reference << '\n';
}

void WallReturn::Plan(std::vector<case_io::TransportSourceData> const& sources,
                      amrex::BoxArray const& boxes,
                      amrex::DistributionMapping const& mapping,
                      amrex::Geometry const& geometry, Point const& center) {
  AMREX_ALWAYS_ASSERT(sources.size() <=
                      std::size_t(std::numeric_limits<int>::max()));
  // Only the slot mapping is needed. No synthetic volume enters the EB2
  // transport, and no synthesized value is included in its positivity limiter.
  std::vector<case_io::TransportSourceData> addresses;
  addresses.reserve(pending.size());
  std::vector<Job> expanded;
  double max_ratio = 0;
  double const h = geometry.CellSize(0), whole = h * h * h;
  incident_unit = whole;
  int cursor = 0;
  for (std::size_t j = 0; j < pending.size(); ++j) {
    auto& job = pending[j];
    for (int d = 0; d < 3; ++d)
      job.radius[d] += geometry.LoEdge(job.patch[d], d) - center[d];
    while (cursor < int(sources.size()) &&
           sources[cursor].source_cell < job.cell)
      ++cursor;
    job.first = cursor;
    while (cursor < int(sources.size()) &&
           sources[cursor].source_cell == job.cell) {
      auto const& s = sources[cursor++];
      int const q = s.incoming_direction;
      double const w =
          double(d3q19::weight_numerators[q]) / d3q19::weight_denominator;
      // Round the pressure once before the signed sums. Multiplication by
      // a lattice component (0 or ±1) is exact even if the sum is fused.
      double const pressure = 2 * w * s.hit.volume;
      job.pressure[0] += pressure * d3q19::cx[q];
      job.pressure[1] += pressure * d3q19::cy[q];
      job.pressure[2] += pressure * d3q19::cz[q];
    }
    job.end = cursor;
    AMREX_ALWAYS_ASSERT(job.first < job.end);
    auto emit = [&](Job const& row, Cell const& target) {
      expanded.push_back(row);
      auto& src = addresses.emplace_back();
      src.source_cell = job.cell;
      // Two canonical keys retain source order when several cuts share
      // one donor. This is an address table, not an incident direction.
      src.incoming_direction = row.traction_only ? 2 : 1;
      src.targets.reserve(d3q19::ndir - 1);
      for (int q = 1; q < d3q19::ndir; ++q)
        src.targets.push_back({target, q, {}});
    };
    double const volume = sources[job.first].fluid.volume;
    if (job.cell == job.patch) {
      // Keep all of the reflected response at its original cell. Only
      // the area-based model traction is shared. Both recipients get
      // the same impulse density regardless of the cut volume.
      auto partner = job;
      partner.traction_only = true;
      partner.first = partner.end = 0;
      partner.pressure = {};
      job.area_dt = partner.area_dt * (volume / (volume + whole));
      partner.area_dt -= job.area_dt;
      emit(job, job.cell);
      emit(partner, donors[j]);
    } else
      emit(job, job.cell);
    max_ratio = std::max(max_ratio, job.area_dt / volume);
  }
  pending.swap(expanded);
  std::vector<Job>().swap(expanded);
  std::vector<Cell>().swap(donors);
  pd::ReduceRealMax(max_ratio);
  amrex::Print() << "WALL_SUPPORT shared=1"
                 << " max_area_dt_over_volume=" << max_ratio << '\n';
  even = std::make_unique<ReflectedTargetRoutes>(addresses, boxes, mapping,
                                                 geometry, true);
  // The opposite phase uses the canonical keys now owned by even.
  decltype(addresses)().swap(addresses);
  odd =
      std::make_unique<ReflectedTargetRoutes>(*even, boxes, mapping, geometry);
  increments.resize(18 * pending.size(), amrex::GrowthStrategy::Exact);
}

void WallReturn::PlanArrival(
    ReflectedTargetRoutes const& physical,
    std::vector<case_io::TransportSourceData> const& sources,
    std::vector<double> const& odd_volumes) {
  std::vector<IncidentBin> bins;
  double max_error = 0.;
  // The odd plan always routes to physical target owners, independent of
  // the current storage phase. Reversibility gives the same geometric
  // support at departure and arrival, but their population masses differ.
  auto routes = physical.TargetRoutes();
  std::vector<Arrival> list;
  std::size_t j = 0;
  for (auto& job : pending) {
    if (job.traction_only)
      continue;
    job.begin_arrival = int(list.size());
    while (j < routes.size() && routes[j].target_cell <= job.cell) {
      auto const& r = routes[j];
      if (r.incoming_direction != r.outgoing_direction) {
        AMREX_ALWAYS_ASSERT(r.target_cell == job.cell &&
                            r.outgoing_direction ==
                                d3q19::opposite[r.incoming_direction]);
        list.push_back({r.incoming_direction, int(j)});
      }
      ++j;
    }
    job.end_arrival = int(list.size());
    AMREX_ALWAYS_ASSERT(job.end_arrival > job.begin_arrival);
    {
      // The route table is already in physical output order. Preserve
      // canonical path order within each direction, also on seams.
      AMREX_ALWAYS_ASSERT(list.size() <= odd_volumes.size());
      int const first = int(bins.size());
      int prev = 0;
      double reverse[18]{};
      for (int k = job.first; k < job.end; ++k) {
        auto const& s = sources[k];
        reverse[d3q19::opposite[s.incoming_direction] - 1] = s.hit.volume;
      }
      for (int k = job.begin_arrival; k < job.end_arrival; ++k) {
        int const q = d3q19::opposite[list[k].direction];
        double const volume = odd_volumes[k];
        AMREX_ALWAYS_ASSERT(q >= prev && volume > 0. && std::isfinite(volume));
        if (prev != q)
          bins.push_back({0., q, k + 1});
        bins.back().volume += volume;
        bins.back().end = k + 1;
        prev = q;
      }
      for (int k = first; k < int(bins.size()); ++k) {
        auto const& b = bins[k];
        reverse[b.q - 1] -= b.volume;
      }
      for (double v : reverse)
        max_error = std::max(max_error, std::abs(v) / incident_unit);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          max_error < 1.e-11,
          "Incoming EB2 quadrature differs from reversed support.");
      job.incident_slot = int(pending_sites.size());
      pending_sites.push_back(
          incident::Prepare(bins.data(), first, int(bins.size())));
    }
  }
  for (; j < routes.size(); ++j)
    AMREX_ALWAYS_ASSERT(routes[j].incoming_direction ==
                        routes[j].outgoing_direction);
  lbm3d::detail::CopyToDevice(list, arrival);
  {
    AMREX_ALWAYS_ASSERT(list.size() == odd_volumes.size());
    lbm3d::detail::CopyToDevice(bins, incident_bins);
    amrex::Long counts[] = {amrex::Long(pending_sites.size()),
                            amrex::Long(list.size()), amrex::Long(bins.size())};
    pd::ReduceLongSum(counts, 3);
    pd::ReduceRealMax(max_error);
    amrex::Print() << std::setprecision(17)
                   << "INCIDENT_PLAN rule=1 sites=" << counts[0]
                   << " arrivals=" << counts[1] << " bins=" << counts[2]
                   << " limited=0 min_gain=1 geometry=" << max_error
                   << " plan_bytes="
                   << std::size_t(counts[0]) *
                              (sizeof(IncidentSite) + sizeof(IncidentError)) +
                          std::size_t(counts[2]) * sizeof(IncidentBin)
                   << '\n';
  }
}

void WallReturn::Bind(ReflectedSampleIndex const& samples) {
  if (pressure)
    pressure->Bind(samples, pending);
  for (auto& job : pending) {
    if (!job.traction_only) {
      auto& site = pending_sites.at(job.incident_slot);
      site.sample = samples.Find(job.cell);
      AMREX_ALWAYS_ASSERT(site.sample >= 0);
    }
    job.density = samples.Find(job.patch);
    AMREX_ALWAYS_ASSERT(job.density >= 0);
  }
  {
    lbm3d::detail::CopyToDevice(pending_sites, incident_sites);
    std::vector<IncidentError> zeros(pending_sites.size());
    lbm3d::detail::CopyToDevice(zeros, incident_errors);
    std::vector<IncidentSite>().swap(pending_sites);
  }
  jobs.Upload(pending);
  if (!jobs.empty())
    failure.Define();
  std::vector<Job>().swap(pending);
}

RoutedMassView WallReturn::Compute(PostCollisionCellValues const* samples,
                                   double const* velocities, double nu,
                                   bool old_even, RoutedMassView arrivals) {
#if LBM_ENABLE_TEST_HOOKS
  if (test::return_timing)
    test::return_timing(false);
#endif
  ++incident_steps;
  auto const* sites = incident_sites.data();
  auto const* bins = incident_bins.data();
  auto* errors = incident_errors.data();
  auto const unit = incident_unit;
  auto const* links = arrival.data();
  auto* mass = increments.data();
  auto const* target = pressure ? pressure->Evaluate(jobs.data(), samples,
                                                     velocities, nu, parameters)
                                : nullptr;
  auto const law = parameters.inner;
  int const count = int(jobs.size());
  auto* bad = count ? failure.Reset(count) : nullptr;
  jobs.Submit([=] AMREX_GPU_DEVICE(Job const& j, int index) noexcept {
    double const rho = PatchDensity(samples[j.density]);
    auto const& n = j.normal;
    auto const* u = velocities + 3 * j.donor;
    incident::Collected gathered{};
    if (!j.traction_only) {
      auto const& site = sites[j.incident_slot];
      gathered = incident::Collect(site, bins, links, arrivals, j.begin_arrival,
                                   n, samples[site.sample]);
      if (!gathered.valid) {
        amrex::Gpu::Atomic::Min(bad, index);
        return;
      }
    }
    Point body = gathered.body;
    double un = 0, bn = 0;
    for (int d = 0; d < 3; ++d) {
      // Retain the discrete isotropic pressure, including its oblique
      // quadrature error. Remove only tangential excess above that pressure.
      body[d] -= rho * j.pressure[d];
      bn += body[d] * n[d];
      un += u[d] * n[d];
    }
    Point tangential{};
    double square = 0;
    for (int d = 0; d < 3; ++d) {
      tangential[d] = u[d] - un * n[d];
      square += tangential[d] * tangential[d];
    }
    double const speed = std::sqrt(square);
    WallShear shear;
    if (target) {
      double const tau = target[j.patch_slot].magnitude;
      shear = {0., tau, tau >= 0.};
    } else
      shear = SpaldingLaw::Solve(speed, j.distance, nu, rho, law);
    if (!shear.converged || !(rho > 0) || !std::isfinite(rho) ||
        !std::isfinite(speed) || !std::isfinite(shear.stress_magnitude)) {
      amrex::Gpu::Atomic::Min(bad, index);
      return;
    }
    double const scale =
        speed > 0 ? j.area_dt * shear.stress_magnitude / speed : 0;
    Point a{};
    for (int d = 0; d < 3; ++d)
      a[d] = body[d] - bn * n[d] - scale * tangential[d];
    auto* out = mass + 18 * index;
    if (j.traction_only) {
      for (int q = 1; q < d3q19::ndir; ++q)
        out[q - 1] = MinimumReturnMass(q, a);
    } else if (!incident::Reconstruct(sites[j.incident_slot], bins, gathered,
                                      out, unit, errors[j.incident_slot], a))
      amrex::Gpu::Atomic::Min(bad, index);
  });
  int const failed = count ? failure.Finish() : count;
  if (failed != count) {
    Job job{};
    auto const* row = jobs.data() + failed;
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, row, row + 1, &job);
    throw std::runtime_error(
        "Invalid wall state or reconstruction at rank " +
        std::to_string(pd::MyProc()) + ", local job " + std::to_string(failed) +
        ", cell (" + std::to_string(job.cell[0]) + "," +
        std::to_string(job.cell[1]) + "," + std::to_string(job.cell[2]) +
        "), d/h=" + std::to_string(job.distance));
  }

#if LBM_ENABLE_TEST_HOOKS
  if (test::return_timing)
    test::return_timing(true);
  if (test::arrival_probe)
    test::arrival_probe(jobs, links, arrivals, mass, samples, velocities,
                        target);
  if (test::return_probe)
    test::return_probe(jobs, increments);
#endif
  // Borrow routed values before the next AA exchange reuses its staging.
  // This kernel only observes completed outputs on requested fine steps.
  if (countdown > 0 && --countdown == 0) {
    observations.resize(jobs.size(), amrex::GrowthStrategy::Exact);
    auto* obs = observations.data();
    double const h = std::cbrt(unit);
    jobs.Submit([=] AMREX_GPU_DEVICE(Job const& j, int i) noexcept {
      WallObservation r{};
      r.patch = j.patch;
      r.source = j.cell;
      r.partner = j.traction_only;
      r.area = j.area_dt / h;
      r.distance = j.distance;
      r.normal = j.normal;
      r.density = PatchDensity(samples[j.density]);
      auto const* u = velocities + 3 * j.donor;
      r.velocity = {u[0], u[1], u[2]};
      auto t = incident::Tangent(r.velocity, j.normal);
      double const speed = std::sqrt(incident::Dot(t, t));
      auto const ref =
          SpaldingLaw::Solve(speed, j.distance, nu, r.density, law);
      r.friction = r.reference = ref.friction_speed;
      double shear = ref.stress_magnitude;
      if (target) {
        auto const& a = target[j.patch_slot];
        r.gradient = a.gradient;
        r.beta = a.beta;
        r.blend = a.blend;
        r.root = a.root;
        shear = a.magnitude;
        r.friction = std::sqrt(shear / r.density);
      }
      r.reference_yplus = r.distance * r.reference / nu;
      r.yplus = r.distance * r.friction / nu;
      Point excess{};
      for (int k = j.begin_arrival; k < j.end_arrival; ++k) {
        auto const& link = links[k];
        auto const c = incident::Velocity(link.direction);
        for (int d = 0; d < 3; ++d)
          excess[d] += 2. * c[d] * arrivals[link.route];
      }
      for (int q = 1; q < 19; ++q) {
        auto const c = incident::Velocity(q);
        for (int d = 0; d < 3; ++d)
          excess[d] -= c[d] * mass[18 * i + q - 1];
      }
      for (int d = 0; d < 3; ++d) {
        r.force[d] = excess[d] / h;
        excess[d] -= r.density * j.pressure[d];
      }
      double const dn = incident::Dot(excess, j.normal);
      double const pn =
          dn + (r.density - 1.) * incident::Dot(j.pressure, j.normal);
      for (int d = 0; d < 3; ++d) {
        r.pressure[d] = pn * j.normal[d] / h;
        r.static_force[d] = (r.density - 1.) * r.area * j.normal[d] / 3.;
        r.traction[d] = (excess[d] - dn * j.normal[d]) / h;
        r.target[d] = speed > 0 ? r.area * shear * t[d] / speed : 0.;
      }
      obs[i] = r;
    });
  }
  return Routes(old_even).RouteDevice(increments);
}
namespace {
// Per-site extrema cover the fine steps since initialization or restart.
// Only the three maxima leave the device, also on the production sample path.
void ReportIncident(
    amrex::Gpu::DeviceVector<WallReturn::IncidentError> const& errors,
    int steps) {
  double e[3]{};
  if (!errors.empty()) {
    using Max = amrex::ReduceOpMax;
    amrex::ReduceOps<Max, Max, Max> op;
    amrex::ReduceData<double, double, double> data(op);
    auto const* rows = errors.data();
    op.eval(int(errors.size()), data,
            [=] AMREX_GPU_DEVICE(
                int i) noexcept -> amrex::GpuTuple<double, double, double> {
              auto const& r = rows[i];
              return {r.mass, r.momentum, r.change};
            });
    auto const result = data.value();
    e[0] = amrex::get<0>(result);
    e[1] = amrex::get<1>(result);
    e[2] = amrex::get<2>(result);
  }
  pd::ReduceRealMax(e, 3);
  amrex::Print() << std::setprecision(17) << "INCIDENT_CHECK steps=" << steps
                 << " mass=" << e[0] << " momentum=" << e[1]
                 << " change=" << e[2] << '\n';
}
} // namespace

std::vector<WallObservation> WallReturn::Observations() const {
  AMREX_ALWAYS_ASSERT(!countdown && observations.size() == jobs.size());
  ReportIncident(incident_errors, incident_steps);
  std::vector<WallObservation> result(observations.size());
  if (!result.empty())
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, observations.begin(),
                     observations.end(), result.begin());
  return result;
}

#if LBM_ENABLE_TEST_HOOKS
void IncidentAccess::Check(WallReturn const& plan, int steps) {
  AMREX_ALWAYS_ASSERT(steps == plan.incident_steps);
  ReportIncident(plan.incident_errors, steps);
}
#endif

ReflectedBodyLoad WallReturn::Load() const {
  if (jobs.empty())
    return {};
  // Recover the actual emitted first moment with the opposite sign for
  // the body. Its point of application is the EB2 area centroid.
  using Sum = amrex::ReduceOpSum;
  amrex::ReduceOps<Sum, Sum, Sum, Sum, Sum, Sum> op;
  amrex::ReduceData<double, double, double, double, double, double> data(op);
  auto const* mass = increments.data();
  auto const* plan = jobs.data();
  op.eval(
      int(jobs.size()), data,
      [=] AMREX_GPU_DEVICE(int i) noexcept
          -> amrex::GpuTuple<double, double, double, double, double, double> {
        constexpr auto x = d3q19::cx, y = d3q19::cy, z = d3q19::cz;
        Point p{};
        for (int q = 1; q < d3q19::ndir; ++q) {
          double const m = mass[18 * i + q - 1];
          p[0] -= x[q] * m;
          p[1] -= y[q] * m;
          p[2] -= z[q] * m;
        }
        auto const& r = plan[i].radius;
        return {p[0],
                p[1],
                p[2],
                r[1] * p[2] - r[2] * p[1],
                r[2] * p[0] - r[0] * p[2],
                r[0] * p[1] - r[1] * p[0]};
      });
  auto const result = data.value();
  return {
      {amrex::get<0>(result), amrex::get<1>(result), amrex::get<2>(result)},
      {amrex::get<3>(result), amrex::get<4>(result), amrex::get<5>(result)}};
}

void WallReturn::AddStorage(ReflectedStorage& bytes) const {
  bytes.Count(bytes.device, jobs, increments, arrival, observations,
              incident_sites, incident_bins, incident_errors);
  if (pressure)
    pressure->AddStorage(bytes);
  failure.AddStorage(bytes);
  even->AddStorage(bytes);
  odd->AddStorage(bytes);
}
} // namespace lbm3d::ibm::detail
