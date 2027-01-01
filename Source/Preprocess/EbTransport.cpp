#include "EbTransport.H"
#include "EbGuards.H"
#include "EbSubdivisions.H"
#include "ParallelGeometry.H"

#include <AMReX_Array.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_EBData.H>
#include <AMReX_LUSolver.H>
#include <AMReX_MultiFab.H>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace lbm3d::preprocess {
namespace {
using amrex::IntVect;
using case_io::Point3;
using case_io::TransportMoment;

constexpr double epsilon = std::numeric_limits<double>::epsilon();
constexpr double capacity = 0.125;

[[noreturn]] void InvalidCell(IntVect const& cell, char const* reason) {
  std::ostringstream message;
  message << "EB2 transport at " << cell << ": " << reason;
  throw std::invalid_argument(message.str());
}

// A single route can aggregate thousands of substep contributions in
// different orders when traced from opposite ends. Keep Kahan corrections
// local to assembly, never in the transport record.
void Accumulate(double& sum, double& correction, double value) {
  double const adjusted = value - correction;
  double const next = sum + adjusted;
  correction = (next - sum) - adjusted;
  sum = next;
}

struct MomentSum {
  TransportMoment total;
  TransportMoment correction;
  void Add(double volume, Point3 const& point) {
    Accumulate(total.volume, correction.volume, volume);
    for (int d = 0; d < 3; ++d) {
      Accumulate(total.first_moment[d], correction.first_moment[d],
                 volume * point[d]);
    }
  }
};

struct RouteSum {
  case_io::CellIndex target;
  int reflections;
  MomentSum departure, arrival, first_contact;
};

struct DirectionSum {
  // Most directions reach a single (target, reflection count) pair. Keep its
  // compensated sums local to this trace and allocate only for other pairs.
  std::optional<RouteSum> first;
  amrex::PODVector<RouteSum> routes;
  MomentSum impulse;
  std::array<double, 6> second{}, correction{};

  RouteSum& Route(case_io::CellIndex const& cell, int reflections) {
    auto matches = [&](RouteSum const& part) {
      return part.target == cell && part.reflections == reflections;
    };
    if (!first)
      return first.emplace(RouteSum{cell, reflections, {}, {}, {}});
    if (matches(*first))
      return *first;
    auto const it = std::find_if(routes.begin(), routes.end(), matches);
    if (it != routes.end())
      return *it;
    // Initialize every sum and correction before publishing the new route.
    // Record uses this reference only until the next lookup.
    routes.push_back(RouteSum{cell, reflections, {}, {}, {}});
    return routes.back();
  }
};

int Sign(int corner, int axis) { return (corner & (1 << axis)) ? 1 : -1; }

// Maximize the sum of binary entropies of the eight occupancies p_s.
// With basis b_s=(1,s_x,s_y,s_z), stationarity gives
// p_s = logistic(lambda . b_s). Newton solves sum(p_s b_s/8) = (V,2 V c).
// These are quadrature points, not samples of the solid indicator at nodes.
std::array<double, 8> FitWeights(IntVect const& cell, double fraction,
                                 Point3 const& centroid) {
  std::array<double, 8> weights{};
  if (fraction == 1.) {
    // Coincident grid faces can leave a roundoff-sized centroid offset.
    // Apply the same moment residual bound as for the interior fit.
    if (std::any_of(centroid.begin(), centroid.end(), [](double offset) {
          return std::abs(2 * offset) > 8 * epsilon;
        })) {
      InvalidCell(cell, "full EB2 cell with nonzero centroid");
    }
    weights.fill(capacity);
    return weights;
  }
  // Update odds multiplicatively. This resolves relative changes even when
  // a tiny cut's log odds are too large to absorb the last Newton increment.
  std::array<double, 8> occupied{}, vacant{};
  occupied.fill(fraction);
  vacant.fill(1. - fraction);
  constexpr int max_iterations = 64;
  constexpr double max_update = 4.;
  for (int iteration = 0; iteration < max_iterations; ++iteration) {
    std::array<double, 4> residual{fraction, 2 * fraction * centroid[0],
                                   2 * fraction * centroid[1],
                                   2 * fraction * centroid[2]};
    amrex::Array2D<double, 0, 3, 0, 3, amrex::Order::C> jacobian{};
    for (int corner = 0; corner < 8; ++corner) {
      int const basis[4]{1, Sign(corner, 0), Sign(corner, 1), Sign(corner, 2)};
      weights[corner] = capacity * occupied[corner];
      double const derivative = weights[corner] * vacant[corner];
      for (int i = 0; i < 4; ++i) {
        residual[i] -= weights[corner] * basis[i];
        for (int j = 0; j < 4; ++j) {
          jacobian(i, j) += derivative * basis[i] * basis[j];
        }
      }
    }
    if (std::all_of(residual.begin(), residual.end(), [&](double error) {
          return std::abs(error) <= 8 * epsilon * fraction;
        })) {
      return weights;
    }
    amrex::LUSolver<4, double> const solve(jacobian);
    std::array<double, 4> update{};
    solve(update.data(), residual.data());
    double damping = 1.;
    for (double value : update) {
      if (!std::isfinite(value)) {
        InvalidCell(cell, "singular EB2 moment fit; refine geometry");
      }
      damping = std::max(damping, std::abs(value) / max_update);
    }
    for (int corner = 0; corner < 8; ++corner) {
      double change = update[0];
      for (int d = 0; d < 3; ++d) {
        change += Sign(corner, d) * update[d + 1];
      }
      double const next = occupied[corner] * std::exp(change / damping);
      double const normalization = next + vacant[corner];
      occupied[corner] = next / normalization;
      vacant[corner] /= normalization;
    }
  }
  InvalidCell(cell,
              "bounded EB2 quadrature failed to converge; refine geometry");
}

Point3 Position(IntVect const& offset, int corner) {
  Point3 point{};
  for (int d = 0; d < 3; ++d) {
    point[d] = offset[d] + ((corner >> d) & 1);
  }
  return point;
}

void Record(DirectionSum& direction, int q, int reflections, IntVect const& end,
            int subdivisions, int corner, int first_step, Point3 const& start,
            double volume) {
  auto const target = amrex::coarsen(end, subdivisions);
  case_io::CellIndex const cell{target[0], target[1], target[2]};
  auto& route = direction.Route(cell, reflections);
  route.departure.Add(volume, start);
  route.arrival.Add(volume, Position(end - target * subdivisions, corner));
  if (first_step > 0) {
    double const elapsed = first_step - 0.5;
    Point3 const wall{start[0] + elapsed * d3q19::cx[q],
                      start[1] + elapsed * d3q19::cy[q],
                      start[2] + elapsed * d3q19::cz[q]};
    route.first_contact.Add(volume, wall);
  }
  if (reflections % 2) {
    direction.impulse.Add(volume, start);
    int component = 0;
    for (int i = 0; i < 3; ++i) {
      for (int j = i; j < 3; ++j) {
        Accumulate(direction.second[component], direction.correction[component],
                   volume * start[i] * start[j]);
        ++component;
      }
    }
  }
}
} // namespace

void CheckEbRow(TransportMoment const& sum, TransportMoment const& fluid,
                Point3 const& cell_size, int contributions) {
  double const tolerance = 64 * epsilon * (contributions + 1.) * fluid.volume;
  double const full = cell_size[0] * cell_size[1] * cell_size[2];
  if (contributions < 0 || !std::isfinite(fluid.volume) || fluid.volume < 0 ||
      !std::isfinite(full) || !(full > 0) ||
      fluid.volume > full * (1 + 64 * epsilon) ||
      !case_io::TargetRowVolumeCloses(sum.volume, fluid.volume, full) ||
      std::abs(sum.volume - fluid.volume) > tolerance) {
    throw std::invalid_argument("EB2 transport volume does not close.");
  }
  for (int d = 0; d < 3; ++d) {
    if (!(cell_size[d] > 0) || !std::isfinite(cell_size[d]) ||
        !std::isfinite(sum.first_moment[d]) ||
        !std::isfinite(fluid.first_moment[d]) ||
        std::abs(sum.first_moment[d] - fluid.first_moment[d]) >
            tolerance * cell_size[d]) {
      std::ostringstream message;
      message.precision(17);
      message << "EB2 transport first moment does not close at axis " << d
              << ", computed=" << sum.first_moment[d]
              << ", expected=" << fluid.first_moment[d]
              << ", volume=" << fluid.volume
              << ", contributions=" << contributions;
      throw std::invalid_argument(message.str());
    }
  }
}

EbTransportView::EbTransportView(amrex::EBFArrayBoxFactory const& factory,
                                 amrex::MFIter const& tile, int subdivisions,
                                 double length_unit)
    : m_valid(tile.validbox()),
      m_width{factory.Geom().CellSize(0), factory.Geom().CellSize(1),
              factory.Geom().CellSize(2)},
      m_subdivisions(subdivisions) {
  if (!(length_unit > 0.) || !std::isfinite(length_unit)) {
    throw std::invalid_argument("EB2 length unit must be positive and finite.");
  }
  for (double& width : m_width)
    width *= length_unit;
  if ((subdivisions != 1 && !ValidEbSubdivisions(subdivisions)) ||
      !m_valid.coarsenable(subdivisions) ||
      amrex::refine(amrex::coarsen(m_valid, subdivisions), subdivisions) !=
          m_valid ||
      factory.getVolFrac().nGrowVect().min() < EbTransportHalo(subdivisions) ||
      !factory.boxArray()[tile.index()].contains(m_valid)) {
    throw std::invalid_argument("EB2 transport requires 1, 2, 4 or 8 aligned "
                                "subdivisions and a full cell halo.");
  }
  m_data = factory.getEBData(tile);
  m_cells = {m_data.get<amrex::EBData_t::cellflag>(),
             m_data.get<amrex::EBData_t::volfrac>(),
             m_data.get<amrex::EBData_t::centroid>()};
  auto const halo = EbTransportRegion(m_valid, subdivisions);
  // Validate the entire halo. Only cut cells ever look up a weight slot.
  amrex::Box cut_bounds;
  amrex::PODVector<IntVect> cuts;
  for (amrex::BoxIterator it(halo); it.ok(); ++it) {
    auto const& cell = it();
    auto const flag = m_cells.flags(cell);
    double const fraction = m_cells.fraction(cell);
    if ((flag.isCovered() && fraction == 0) ||
        (flag.isRegular() && fraction == 1)) {
      continue;
    }
    if (!flag.isSingleValued() || !m_cells.centroid ||
        !(fraction > 0 && fraction <= 1)) {
      InvalidCell(cell, "expected a single EB2 fluid region and valid volume");
    }
    if (cuts.size() >= std::numeric_limits<int>::max()) {
      InvalidCell(cell, "too many cut cells in transport tile");
    }
    amrex::Box const point(cell, cell);
    if (cuts.empty())
      cut_bounds = point;
    else
      cut_bounds.minBox(point);
    cuts.push_back(cell);
  }
  m_valid.coarsen(subdivisions);
  if (cuts.empty())
    return;

  // Each cut occurs once. Its halo traversal position fixes the slot
  // independently of the order in which workers fit the weights.
  m_cut_index.resize(cut_bounds, 1);
  auto const indices = m_cut_index.array();
  m_cut_weights.resize(cuts.size(), amrex::GrowthStrategy::Exact);
  ParallelGeometry(cuts.size(), GeometryWorkerCount(), [&](std::size_t i) {
    auto const& cell = cuts[i];
    indices(cell) = static_cast<int>(i);
    Point3 center{};
    for (int d = 0; d < 3; ++d) {
      center[d] = m_cells.centroid(cell, d);
      if (!std::isfinite(center[d]) || std::abs(center[d]) > 0.5) {
        InvalidCell(cell, "invalid EB2 centroid");
      }
    }
    m_cut_weights[i] = FitWeights(cell, m_cells.fraction(cell), center);
  });
}

std::array<double, 8> EbTransportView::Weights(IntVect const& cell) const {
  auto const flag = m_cells.flags(cell);
  if (flag.isRegular()) {
    std::array<double, 8> full;
    full.fill(capacity);
    return full;
  }
  if (flag.isCovered()) {
    return {};
  }
  return m_cut_weights[m_cut_index.const_array()(cell)];
}

EbTransportCell EbTransportView::Build(IntVect const& source, Halo halo) const {
  if (!m_valid.contains(source)) {
    InvalidCell(source, "source outside owned box");
  }
  int const steps = m_subdivisions;
  Point3 const cell_size{steps * m_width[0], steps * m_width[1],
                         steps * m_width[2]};
  auto const fine_box = amrex::refine(amrex::Box(source, source), steps);
  // A regular halo guarantees straight flight for every phase and velocity.
  bool regular = halo == Halo::Unchecked;
  auto const neighborhood = EbTransportRegion(fine_box, steps);
  for (amrex::BoxIterator it(neighborhood); regular && it.ok(); ++it)
    regular = m_cells.flags(it()).isRegular();
  if (!regular)
    return Trace(source, fine_box, cell_size);
  EbTransportCell result;
  result.source = {source[0], source[1], source[2]};
  result.fluid.volume = cell_size[0] * cell_size[1] * cell_size[2];
  for (int d = 0; d < 3; ++d) {
    result.fluid.first_moment[d] = 0.5 * cell_size[d] * result.fluid.volume;
  }
  for (int q = 0; q < d3q19::ndir; ++q) {
    case_io::CellIndex const target{source[0] + d3q19::cx[q],
                                    source[1] + d3q19::cy[q],
                                    source[2] + d3q19::cz[q]};
    result.directions[q].routes.push_back(
        {target, q, 0, result.fluid, result.fluid, {}});
  }
  return result;
}

EbTransportCell EbTransportView::Trace(IntVect const& source,
                                       amrex::Box const& fine_box,
                                       Point3 const& cell_size) const {
  auto const& flags = m_cells.flags;
  EbTransportCell result;
  result.source = {source[0], source[1], source[2]};
  int const steps = m_subdivisions;
  double const fine_volume = m_width[0] * m_width[1] * m_width[2];
  // Accumulate in fine lattice units so that repeated whole-cell additions
  // are exact even when the physical grid spacing is not a power of two.
  auto const lower = fine_box.smallEnd();
  std::array<DirectionSum, d3q19::ndir> sums;
  MomentSum fluid;
  for (amrex::BoxIterator it(fine_box); it.ok(); ++it) {
    IntVect const fine = it();
    auto const initial = Weights(fine);
    double const fraction = m_cells.fraction(fine);
    if (fraction == 0) {
      continue;
    }
    Point3 center{};
    for (int d = 0; d < 3; ++d) {
      double const offset =
          flags(fine).isRegular() ? 0. : m_cells.centroid(fine, d);
      center[d] = fine[d] - lower[d] + 0.5 + offset;
    }
    fluid.Add(fraction, center);

    // Labels present at all eight corners start with the same interval
    // for every velocity. Only corner zero tracks its surviving branches.
    double const common =
        flags(fine).isRegular()
            ? capacity
            : *std::min_element(initial.begin(), initial.end());
    for (int q = 1; q < d3q19::ndir; ++q) {
      IntVect const velocity(d3q19::cx[q], d3q19::cy[q], d3q19::cz[q]);
      auto& direction = sums[q];
      // An open line of regular cells transmits every corner unchanged.
      // Keep the original corner order and compensated moment updates.
      if (flags(fine).isRegular()) {
        auto end = fine;
        int step = 0;
        for (; step < steps; ++step) {
          auto const next = end + velocity;
          if (!flags(next).isRegular() || !EbLinkConnected(flags, end, next))
            break;
          end = next;
        }
        if (step == steps) {
          for (int corner = 0; corner < 8; ++corner)
            Record(direction, q, 0, end, steps, corner, 0,
                   Position(fine - lower, corner), initial[corner]);
          continue;
        }
      }
      // Each phase carries a continuum of labels [0,w). A label crosses
      // a link iff it exists at both ends and the EB2 connection is open
      // in both directions. Otherwise it reverses halfway through this
      // substep. Retain the label (including its lower bound) on return.
      // Use signed offsets from the source. A weight is read only once
      // its site is known, including after direction reversals.
      constexpr int reach = eb_max_subdivisions;
      amrex::Array1D<std::array<double, 8>, -reach, reach> line;
      amrex::Array1D<bool, -reach, reach> known{};
      // All corners share this line. The lower endpoint identifies a link
      // in either direction because EB2 must admit it at both ends.
      enum class LinkState : unsigned char { Unknown, Open, Blocked };
      amrex::Array1D<LinkState, -reach, reach - 1> links{};
      line(0) = initial;
      known(0) = true;
      for (int corner = 0; corner < 8; ++corner) {
        if (initial[corner] == 0) {
          continue;
        }
        auto const start = Position(fine - lower, corner);
        auto trace = [&](auto const& self, int remaining, int offset, int hits,
                         int first_step, double begin, double end,
                         double all_begin, double all_end) -> void {
          auto const here = fine + velocity * offset;
          if (remaining == 0) {
            Record(direction, q, hits, here, steps, corner, first_step, start,
                   end - begin);
            if (hits % 2 && all_end > all_begin) {
              // For the common part only, replace the corner variance
              // (1/4) by the uniform fine cube variance (1/12).
              double const volume = 8 * (all_end - all_begin);
              for (int d : {0, 3, 5})
                Accumulate(direction.second[d], direction.correction[d],
                           volume * (1. / 12. - .25));
            }
            return;
          }
          int const sign = hits % 2 ? -1 : 1;
          int const next = offset + sign;
          AMREX_ASSERT(-steps <= next && next <= steps);
          auto const there = fine + velocity * next;
          double pass = begin;
          double all_pass = all_begin, all_return = all_begin;
          auto& link = links(std::min(offset, next));
          if (link == LinkState::Unknown)
            link = EbLinkConnected(flags, here, there) ? LinkState::Open
                                                       : LinkState::Blocked;
          if (link == LinkState::Open) {
            if (!known(next)) {
              line(next) = Weights(there);
              known(next) = true;
            }
            pass = std::clamp(line(next)[corner], begin, end);
            if (all_end > all_begin) {
              auto const& weights = line(next);
              auto const range =
                  std::minmax_element(weights.begin(), weights.end());
              all_pass = std::min(all_end, *range.first);
              all_return = std::max(all_begin, *range.second);
            }
          }
          if (pass > begin) {
            self(self, remaining - 1, next, hits, first_step, begin, pass,
                 all_begin, all_pass);
          }
          if (pass < end) {
            self(self, remaining - 1, offset, hits + 1,
                 hits == 0 ? steps - remaining + 1 : first_step, pass, end,
                 all_return, all_end);
          }
        };
        trace(trace, steps, 0, 0, 0, 0, initial[corner], 0.,
              corner == 0 ? common : 0.);
      }
    }
  }
  auto scale = [&](TransportMoment& moment) {
    moment.volume *= fine_volume;
    for (int d = 0; d < 3; ++d) {
      moment.first_moment[d] *= fine_volume * m_width[d];
    }
  };
  result.fluid = fluid.total;
  scale(result.fluid);
  for (int q = 1; q < d3q19::ndir; ++q) {
    auto& direction = result.directions[q];
    auto const& sum = sums[q];
    direction.impulse_support = sum.impulse.total;
    direction.impulse_second = sum.second;
    direction.routes.reserve(sum.routes.size() + sum.first.has_value());
    auto append = [&](RouteSum const& part) {
      int const outgoing = part.reflections % 2 ? d3q19::opposite[q] : q;
      auto& route = direction.routes.emplace_back(
          EbRoute{part.target, outgoing, part.reflections, part.departure.total,
                  part.arrival.total, part.first_contact.total});
      scale(route.departure);
      scale(route.arrival);
      scale(route.first_contact);
    };
    if (sum.first)
      append(*sum.first);
    for (auto const& part : sum.routes)
      append(part);
    scale(direction.impulse_support);
    int component = 0;
    for (int i = 0; i < 3; ++i) {
      for (int j = i; j < 3; ++j) {
        direction.impulse_second[component++] *=
            fine_volume * m_width[i] * m_width[j];
      }
    }
  }
  if (result.fluid.volume > 0) {
    result.directions[0].routes.push_back(
        {result.source, 0, 0, result.fluid, result.fluid});
  }
  for (auto& direction : result.directions) {
    auto& routes = direction.routes;
    std::sort(routes.begin(), routes.end(), [](auto const& a, auto const& b) {
      return std::tie(a.target, a.outgoing_direction, a.reflections) <
             std::tie(b.target, b.outgoing_direction, b.reflections);
    });
    TransportMoment sum;
    for (auto const& route : routes) {
      sum.volume += route.departure.volume;
      for (int d = 0; d < 3; ++d) {
        sum.first_moment[d] += route.departure.first_moment[d];
      }
    }
    try {
      CheckEbRow(sum, result.fluid, cell_size, static_cast<int>(routes.size()));
    } catch (std::invalid_argument const& error) {
      InvalidCell(source, error.what());
    }
  }
  return result;
}

} // namespace lbm3d::preprocess
