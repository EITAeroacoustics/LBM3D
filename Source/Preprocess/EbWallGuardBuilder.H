#ifndef LBM3D_EB_WALL_GUARD_BUILDER_H_
#define LBM3D_EB_WALL_GUARD_BUILDER_H_
#include "EbTransport.H"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <set>
#include <map>

namespace lbm3d::preprocess {
// One worker owns one source. No path list survives the label traversal.
class EbWallGuardBuilder {
  using Row = case_io::EbWallGuard;
  struct Accumulator {
    case_io::Point3 low{}, high{};
    std::set<int> singles;
    std::map<int, case_io::TransportMoment> deposits;
    std::set<std::array<int, 8>> chains;
  };
  std::array<Accumulator, d3q19::ndir> m_rows;
  bool m_response;
  amrex::Array4<double const> m_area;
  double m_area_cap;
  std::map<std::array<int, 3>, double> m_returns;

  // A single hit has independent positivity constraints on BOTH sides.
  // Only its quadrature volumes are free to change. Ordered return chains
  // must retain the same half shares as the prefix and response operators.
  std::array<double, 2> SingleShares(int a, int b, amrex::IntVect const& lower,
                                     double volume) const {
    auto area = [&](int code) {
      auto const node = lower + amrex::IntVect(case_io::WallFacetOffset(code));
      if (!m_area || !m_area.contains(node) || !(m_area(node) > 0.) ||
          !std::isfinite(m_area(node)))
        throw std::runtime_error("Missing positive EB2 wall contact area");
      return std::min(m_area(node), m_area_cap);
    };
    double const first = area(a), second = area(b);
    if (first == second)
      return {.5 * volume, .5 * volume};
    // Resolve the smaller share directly; subtraction would erase it for
    // highly disparate areas. Assign the remainder to the larger facet.
    double const small = volume * (std::min(first, second) / (first + second));
    if (!(small > 0.))
      throw std::runtime_error("EB2 contact share underflow; refine the wall");
    return first <= second ? std::array{small, volume - small}
                           : std::array{volume - small, small};
  }

public:
  // With a = A/h^2, Q moving directions give a nominal roundoff scale
  // Q*eps/a in traction. Use Q*sqrt(eps) as a half-precision-loss scale,
  // not an error bound. Saturating both weights above it retains the old
  // equal split and keeps a sliver's fraction independent of the resolved
  // neighbour's area across directions. EB2 measures area in subcell units.
  EbWallGuardBuilder(bool response, amrex::Array4<double const> area, int n)
      : m_response(response), m_area(area),
        m_area_cap(n * n * (d3q19::ndir - 1) *
                   std::sqrt(std::numeric_limits<double>::epsilon())) {}
  void Record(int q, amrex::IntVect const& fine, amrex::IntVect const& lower,
              case_io::Point3 const& start, double volume, int hits,
              std::array<int, 8> const& offsets,
              amrex::Array4<amrex::EBCellFlag const> const& flags) {
    auto& row = m_rows[q];
    for (int d = 0; d < 3; ++d) {
      if (row.singles.empty() && row.chains.empty())
        row.low[d] = row.high[d] = start[d];
      row.low[d] = std::min(row.low[d], start[d]);
      row.high[d] = std::max(row.high[d], start[d]);
    }
    amrex::IntVect const velocity(d3q19::cx[q], d3q19::cy[q], d3q19::cz[q]);
    auto facet = [&](amrex::IntVect const& node) {
      auto const offset = node - lower;
      return flags(node).isSingleValued()
                 ? case_io::WallFacetCode({offset[0], offset[1], offset[2]})
                 : 0;
    };
    std::array<int, 8> chain{};
    for (int k = 0; k < hits; ++k) {
      auto const here = fine + velocity * offsets[k];
      auto const step = velocity * (k % 2 ? -1 : 1);
      int a = facet(here), b = facet(here + step);
      // A D3Q19 diagonal may touch an aligned EB2 edge with no cut
      // endpoint. Only the two other cells sharing this edge qualify.
      if (!a && !b &&
          std::abs(step[0]) + std::abs(step[1]) + std::abs(step[2]) == 2) {
        for (int d = 0; d < 3; ++d)
          if (step[d]) {
            int const side =
                facet(here + amrex::IntVect::TheDimensionVector(d) * step[d]);
            if (!a)
              a = side;
            else
              b = side;
          }
        if (b && b < a)
          std::swap(a, b);
      }
      if (!a)
        std::swap(a, b);
      if (!a)
        throw std::runtime_error(
            "Missing EB2 facet at fine cell (" + std::to_string(here[0]) + "," +
            std::to_string(here[1]) + "," + std::to_string(here[2]) +
            "). Refine the wall.");
      // Reverse all paths ending in this cell. A reflection encountered in
      // reverse has the same incident q as the corresponding forward hit.
      auto const shares =
          b && hits == 1 && m_response
              ? SingleShares(a, b, lower, volume)
              : std::array{b ? .5 * volume : volume, .5 * volume};
      for (int side = 0; side < (b ? 2 : 1); ++side) {
        int const code = side ? b : a;
        auto& deposit = row.deposits[k % 2 ? -code : code];
        double const share = shares[side];
        deposit.volume += share;
        for (int d = 0; d < 3; ++d)
          deposit.first_moment[d] += share * start[d];
      }
      if (hits == 1) {
        row.singles.insert(a);
        if (b)
          row.singles.insert(b);
        return;
      }
      chain[k] = (a + Row::radix * b) * (k + 1 == hits ? -1 : 1);
    }
    row.chains.insert(chain);
    if (!m_response)
      return;
    // The incident mass at hit j contains every previous change, including
    // a first contact on a path with three or more reversals.
    for (int j = 1; j < hits; ++j) {
      int later = std::abs(chain[j]);
      for (int i = 0; i < j; ++i) {
        int earlier = std::abs(chain[i]);
        double share = volume * (earlier >= Row::radix ? .5 : 1.) *
                       (later >= Row::radix ? .5 : 1.);
        for (int first : {earlier % Row::radix, earlier / Row::radix})
          for (int last : {later % Row::radix, later / Row::radix})
            if (first && last)
              m_returns[{q, i % 2 ? -first : first, j % 2 ? -last : last}] +=
                  share;
      }
    }
  }
  void Finish(EbTransportCell& cell, case_io::Point3 const& width,
              case_io::WallSpin& spin) const {
    spin.center = cell.source;
    double const scale = width[0] * width[1] * width[2];
    for (auto const& [key, volume] : m_returns)
      spin.returns.push_back({key[0], key[1], key[2], volume * scale});
    for (int q = 1; q < d3q19::ndir; ++q) {
      auto const& row = m_rows[q];
      if (row.singles.empty() && row.chains.empty())
        continue;
      auto& out = cell.guards.emplace_back();
      out.q = q;
      for (int d = 0; d < 3; ++d) {
        double const center = cell.fluid.first_moment[d] / cell.fluid.volume;
        out.low[d] = std::min(0., row.low[d] * width[d] - center);
        out.high[d] = std::max(0., row.high[d] * width[d] - center);
      }
      for (auto const& [code, deposit] : row.deposits) {
        case_io::Point3 r{};
        int const c[3] = {d3q19::cx[q], d3q19::cy[q], d3q19::cz[q]};
        for (int d = 0; d < 3; ++d)
          r[d] = scale * (deposit.first_moment[d] * width[d] -
                          deposit.volume * cell.fluid.first_moment[d] /
                              cell.fluid.volume);
        double norm = 0;
        for (int d = 0; d < 3; ++d) {
          int const j = (d + 1) % 3, k = (d + 2) % 3;
          double const angular = r[j] * c[k] - r[k] * c[j];
          norm += angular * angular;
        }
        spin.deposits.push_back(
            {q, code, scale * deposit.volume, std::sqrt(norm), r});
      }
      for (int code : row.singles)
        out.contacts.push_back(-code);
      for (auto const& chain : row.chains)
        for (int code : chain) {
          out.contacts.push_back(code);
          if (code < 0)
            break;
        }
    }
  }
};
} // namespace lbm3d::preprocess
#endif
