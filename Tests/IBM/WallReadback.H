#ifndef LBM3D_TESTS_WALL_READBACK_H_
#define LBM3D_TESTS_WALL_READBACK_H_

#include "WallReceiverTrace.H"
#include <PhysicalPopulations.H>
#include <WallFeedback.H>
#include <AMReX_Print.H>
#include <cstring>
#include <fstream>
#include <iomanip>

namespace lbm3d::tests {
namespace wall {
using Point = case_io::Point3;
using Cell = case_io::CellIndex;

inline Point Direction(int q) {
  return {double(d3q19::cx[q]), double(d3q19::cy[q]), double(d3q19::cz[q])};
}
inline double Norm(Point const& p) { return std::hypot(p[0], p[1], p[2]); }
inline double Dot(Point const& a, Point const& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
inline Point Add(Point a, Point const& b, double scale = 1.) {
  for (int d = 0; d < 3; ++d)
    a[d] += scale * b[d];
  return a;
}
inline Point Tangent(Point const& a, Point const& n) {
  return Add(a, n, -Dot(a, n));
}

template <class T> auto Read(amrex::Gpu::DeviceVector<T> const& data) {
  std::vector<T> values(data.size());
  if (!values.empty())
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, data.begin(), data.end(),
                     values.begin());
  return values;
}

struct Load {
  Point impulse{}, torque{};
  Point impulse_correction{}, torque_correction{};
  // The serial reference may contain millions of signed contributions.
  // Compensate each component before comparing with the GPU reductions.
  static void AccumulateTerm(double x, double& sum, double& correction) {
    double const term = x - correction;
    double const next = sum + term;
    correction = (next - sum) - term;
    sum = next;
  }
  // First mass moment about the area center. Keep the subcell part even
  // when a zero net impulse produces a pure couple.
  void Accumulate(Point const& c, double mass, Point const& first) {
    for (int i = 0; i < 3; ++i) {
      int const j = (i + 1) % 3, k = (i + 2) % 3;
      AccumulateTerm(c[i] * mass, impulse[i], impulse_correction[i]);
      AccumulateTerm(first[j] * c[k] - first[k] * c[j], torque[i],
                     torque_correction[i]);
    }
  }
  double Error(Load const& other, double volume, double dx) const {
    double const force = Norm(Add(impulse, other.impulse, -1.)) / volume;
    double const moment = Norm(Add(torque, other.torque, -1.)) / (volume * dx);
    AMREX_ALWAYS_ASSERT(std::isfinite(force) && std::isfinite(moment));
    return std::max(force, moment);
  }
};
} // namespace wall

// Verification only. Requests are owned by physical destination, regardless
// of which rank wrote an AA slot. The next Prepare sees a completed halo.
// The caller flushes the last substep separately, before destroying the plan.
class WallReadback {
  using Cell = wall::Cell;
  using Point = wall::Point;

public:
  struct Request {
    Cell cell;
    int box;
  };

private:
  struct Receiver {
    double volume;
    Point arm;
  };
  std::vector<Receiver> m_receivers;
  std::map<Cell, int> m_index;
  std::vector<double> m_mass;
  amrex::Gpu::DeviceVector<Request> m_requests;
  amrex::Gpu::DeviceVector<double> m_values;
  double m_volume;
  std::ofstream m_events;

public:
  void Bind(wall::WallReceiverTrace& trace, ibm::WallFeedback const& fb) const {
    trace.Bind(fb.Receivers(), m_receivers);
  }
  // A locator pass writes only threshold crossings, on receiver owners.
  // Separate rank streams keep the solver log intact without MPI gathers.
  void Locate() {
    m_events.open("hot." + std::to_string(amrex::ParallelDescriptor::MyProc()));
    AMREX_ALWAYS_ASSERT(m_events.good());
    m_events << std::setprecision(17);
  }
  void Close() {
    if (m_events.is_open()) {
      m_events.close();
      AMREX_ALWAYS_ASSERT(m_events.good());
    }
  }

  WallReadback(ibm::WallFeedback const& fb, DistributionFab const& state,
               amrex::Geometry const& geometry,
               std::vector<SurfelBoxData> const& fluid, Point const& center)
      : m_volume(geometry.CellSize(0) * geometry.CellSize(1) *
                 geometry.CellSize(2)) {
    std::map<Cell, SurfelFluidCellData> cut;
    for (auto const& block : fluid)
      for (auto const& f : block.fluid_cells)
        cut.emplace(f.cell, f);
    std::vector<Request> requests;
    std::vector<std::pair<int, amrex::Box>> hits;
    auto const arms = wall::Read(fb.Arms());
    for (auto const& cell : fb.Receivers()) {
      amrex::IntVect const index(cell[0], cell[1], cell[2]);
      state.boxArray().intersections(amrex::Box(index, index), hits);
      AMREX_ALWAYS_ASSERT(hits.size() == 1);
      int const box = state.localindex(hits.front().first);
      AMREX_ALWAYS_ASSERT(box >= 0);
      requests.push_back({cell, box});
      Point position{};
      for (int d = 0; d < 3; ++d)
        position[d] = geometry.ProbLo(d) +
                      (cell[d] - geometry.Domain().smallEnd(d) + .5) *
                          geometry.CellSize(d);
      auto const it = cut.find(cell);
      double const volume = it == cut.end() ? m_volume : it->second.volume;
      auto const arm = wall::Add(
          it == cut.end() ? position : it->second.centroid, center, -1.);
      AMREX_ALWAYS_ASSERT(
          volume > 0. &&
          wall::Norm(wall::Add(arm, arms.at(m_receivers.size()), -1.)) <
              1.e-11 * geometry.CellSize(0));
      AMREX_ALWAYS_ASSERT(
          m_index.emplace(cell, int(m_receivers.size())).second);
      m_receivers.push_back({volume, arm});
    }
    m_requests.resize(requests.size());
    m_values.resize(19 * requests.size());
    if (!requests.empty())
      amrex::Gpu::copy(amrex::Gpu::hostToDevice, requests.begin(),
                       requests.end(), m_requests.begin());
  }

  Point const& Arm(Cell const& cell) const {
    return m_receivers.at(m_index.at(cell)).arm;
  }

  // Recover the remaining force couple from the observed 19 increments,
  // without using any production transfer matrices. Its link distribution
  // must be purely odd with the measured first velocity moment.
  wall::Load CheckMass(ibm::WallFeedback const& fb,
                       std::map<std::pair<Cell, int>, double> const& direct) {
    auto const base = wall::Read(fb.BaseMass());
    m_mass = wall::Read(fb.Guard().CorrectedMass());
    AMREX_ALWAYS_ASSERT(m_mass.size() == base.size() &&
                        base.size() == 19 * m_receivers.size());
    wall::Load reaction;
    double total = 0.;
    for (std::size_t i = 0; i < m_receivers.size(); ++i) {
      Point force{};
      std::array<double, 19> residual{};
      for (int q = 0; q < 19; ++q) {
        auto const k = 19 * i + q;
        double const dm = m_mass[k] - base[k];
        total += dm;
        auto const c = wall::Direction(q);
        reaction.Accumulate(c, -dm, wall::Add({}, m_receivers[i].arm, -dm));
        auto const it = direct.find({fb.Receivers()[i], q});
        residual[q] = dm - (it == direct.end() ? 0. : it->second);
        force = wall::Add(force, c, residual[q]);
        if (q == 0)
          AMREX_ALWAYS_ASSERT(dm == 0.);
      }
      for (int q = 1; q < 19; ++q) {
        double const expected = wall::Dot(force, wall::Direction(q)) *
                                d3q19::weight_numerators[q] / 12.;
        AMREX_ALWAYS_ASSERT(std::abs(residual[q] - expected) <
                            1.e-11 * m_volume);
      }
    }
    AMREX_ALWAYS_ASSERT(std::abs(total) < 1.e-10 * m_volume);
    return reaction;
  }

  auto const& Corrected() const { return m_mass; }
  double Volume(std::size_t i) const { return m_receivers.at(i).volume; }
  std::vector<double> Check(int completed, DistributionFab const& state,
                            PhysicalPopulationReader reader,
                            ibm::WallFeedback const& fb, bool audit_mach,
                            wall::WallReceiverTrace* trace) {
    auto const* requests = m_requests.data();
    auto* values = m_values.data();
    auto const fields = state.const_arrays();
    if (!m_values.empty())
      amrex::ParallelFor(static_cast<amrex::Long>(m_values.size()),
                         [=] AMREX_GPU_DEVICE(amrex::Long k) noexcept {
                           auto const request = requests[k / 19];
                           auto const cell = request.cell;
                           values[k] =
                               reader.Read(fields[request.box], cell[0],
                                           cell[1], cell[2], int(k % 19));
                         });
    auto observed = wall::Read(m_values);
    if (completed == 0)
      return observed;
    if (amrex::ParallelDescriptor::NProcs() > 1)
      m_mass = wall::Read(fb.Guard().CorrectedMass());
    auto const& mass = m_mass;
    AMREX_ALWAYS_ASSERT(observed.size() == mass.size());
    if (trace)
      trace->Cells(completed, fb, mass, observed);
    double minimum = std::numeric_limits<double>::max(), peak = 0., drift = 0.;
    wall::Load rounding;
    std::uint64_t digest = 0;
    for (std::size_t k = 0; k < mass.size(); ++k) {
      auto const& row = m_receivers[k / 19];
      int const q = int(k % 19);
      double const weight =
          double(d3q19::weight_numerators[q]) / d3q19::weight_denominator;
      double const f = mass[k] / row.volume;
      double const decoded =
          DecodePopulation(EncodePopulation(f, weight), weight);
      // Bit-exact through the storage boundary. Independently bound the
      // physical error of rounding the deviation, including FP64 arithmetic.
      double const bound =
          0.5 * std::numeric_limits<Population>::epsilon() *
              std::abs(f - weight) +
          4. * std::numeric_limits<double>::epsilon() * (std::abs(f) + weight);
      AMREX_ALWAYS_ASSERT(
          f > 0. && observed[k] > 0. && std::isfinite(observed[k]) &&
          observed[k] == decoded && std::abs(observed[k] - f) <= bound);
      minimum = std::min(minimum, observed[k]);
      peak = std::max(peak, std::abs(observed[k] - f));
      // Key the physical value by global destination and direction before
      // adding, so a different ownership or traversal order is immaterial.
      std::uint64_t bits;
      std::memcpy(&bits, &observed[k], sizeof(bits));
      for (int coord : fb.Receivers()[k / 19])
        bits = (bits ^ unsigned(coord)) * 1099511628211ULL;
      bits = (bits ^ unsigned(q)) * 1099511628211ULL;
      digest += bits ^ (bits >> 32);
      // The uncorrected transport is identical in both ledgers. Its
      // contribution cancels before the subtraction, including at rest.
      double const change = observed[k] * row.volume - mass[k];
      drift += change;
      rounding.Accumulate(wall::Direction(q), -change,
                          wall::Add({}, row.arm, -change));
    }
    namespace mpi = amrex::ParallelDescriptor;
    double sums[] = {double(m_receivers.size()),
                     drift,
                     rounding.impulse[0],
                     rounding.impulse[1],
                     rounding.impulse[2],
                     rounding.torque[0],
                     rounding.torque[1],
                     rounding.torque[2],
                     0.};
    // Reuse the completed physical populations. The D48 band audit has
    // no body force. Count receiver cells only, once on their owners.
    double limits[] = {-minimum, peak, 0.};
    if (audit_mach) {
      AMREX_ALWAYS_ASSERT(!reader.HasBodyForce());
      for (std::size_t i = 0; i < m_receivers.size(); ++i) {
        auto const u = ComputeMoments(observed.data() + i * d3q19::ndir,
                                      d3q19::cx, d3q19::cy, d3q19::cz);
        double const mach = std::sqrt(3.) * std::hypot(u.ux, u.uy, u.uz);
        AMREX_ALWAYS_ASSERT(std::isfinite(mach));
        limits[2] = std::max(limits[2], mach);
        sums[8] += mach >= .3;
        if (mach >= .3 && m_events.is_open()) {
          auto const& cell = fb.Receivers()[i];
          m_events << completed << ' ' << cell[0] << ' ' << cell[1] << ' '
                   << cell[2] << ' ' << mach << '\n';
        }
      }
    }
    mpi::ReduceRealSum(sums, audit_mach ? 9 : 8);
    mpi::ReduceRealMax(limits, audit_mach ? 3 : 2);
    if (audit_mach) {
      amrex::Print() << std::setprecision(17)
                     << "WALL_RECEIVER_MACH fine=" << completed
                     << " maximum=" << limits[2] << " over=" << sums[8] << "\n";
    }
    BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &digest, 1, MPI_UINT64_T,
                                 MPI_SUM, mpi::Communicator()));
    AMREX_ALWAYS_ASSERT(sums[0] > 0.);
    amrex::Print() << std::setprecision(17)
                   << "WALL_READBACK completed=" << completed
                   << " receivers=" << sums[0] << " digest=" << digest
                   << " min_f=" << -limits[0] << " max_df=" << limits[1]
                   << " dm=" << sums[1]
                   << " dj=" << std::hypot(sums[2], sums[3], sums[4])
                   << " dl=" << std::hypot(sums[5], sums[6], sums[7]) << "\n";
    return observed;
  }
};
} // namespace lbm3d::tests
#endif
