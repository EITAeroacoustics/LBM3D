#ifndef LBM3D_WALL_INCIDENT_PLAN_H_
#define LBM3D_WALL_INCIDENT_PLAN_H_
#include "WallExchange.H"
#include "WallStepView.H"
#include <algorithm>
#include <tuple>

namespace lbm3d::ibm {
// Deposit records are also forward path integrals when addressed from the
// departure cell. q selects the distribution, sign selects the incident
// direction at contact. Each remote source/q sends the smaller of a
// mass per deposit and one shared four-scalar reconstruction.
class WallIncidentPlan : private WallExchange {
public:
  using Cell = case_io::CellIndex;
  using Point = case_io::Point3;
  struct Integral {
    double volume, weight;
    Point moment;

    // One evaluation order on both sides of a partition. The stored first
    // moments are already integrated and must not be normalized again.
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE double
    Mass(double const* src) const noexcept {
      double mass = volume * (src[0] - weight);
      for (int d = 0; d < 3; ++d)
        mass += moment[d] * src[d + 1];
      return mass;
    }
  };
  struct Term {
    int source, wire;
    Integral integral;
  };
  struct Expansion {
    int wire;
    Integral integral;
  };
  struct Hit {
    int slot;
    Point velocity;
  };
  struct Row {
    int first, last;
    Point normal, rest_impulse;
  };

private:
  struct Contact {
    Cell source;
    int q, incident;
    double rest_mass;
    int slot;
  };
  struct Address {
    Cell facet, source;
    int q, incident;
    double volume;
    Point moment;

    Integral Coefficients() const {
      return {volume, d3q19::weight_numerators[q] / 36., moment};
    }
    Contact At(int slot) const {
      return {source, q, incident, volume * Coefficients().weight, slot};
    }
  };
  Exchange m_send, m_recv;
  std::vector<std::pair<Cell, int>> m_sources;
  std::vector<Term> m_terms;
  Device<Term> m_integrals;
  Device<Expansion> m_expand;
  int m_local_count = 0;
  Device<Hit> m_hits;
  Device<Row> m_rows;
  Device<double> m_local, m_rhs, m_available;
  Device<int> m_departures;
  double m_volume;

public:
  WallIncidentPlan(std::vector<case_io::EbBlock> const& blocks, int n,
                   amrex::BoxArray const& boxes,
                   amrex::DistributionMapping const& mapping, double volume)
      : m_volume(volume) {
    namespace mpi = amrex::ParallelDescriptor;
    int const ranks = mpi::NProcs();
    std::vector<std::vector<Address>> outgoing(ranks);
    std::map<Cell, std::vector<Contact>> incoming;
    auto append = [&](Address const& key, int wire) {
      m_sources.emplace_back(key.source, key.q);
      m_terms.push_back({-1, wire, key.Coefficients()});
    };
    for (auto const& block : blocks)
      for (auto const& spin : block.spin)
        for (auto const& d : spin.deposits) {
          auto const facet =
              case_io::WallFacetCell(spin.center, n, std::abs(d.code));
          auto const at = amrex::coarsen(amrex::IntVect(facet), n);
          auto const ids = boxes.intersections(amrex::Box(at, at));
          AMREX_ALWAYS_ASSERT(ids.size() == 1);
          int const owner = mapping[ids.front().first];
          Address const key{facet,    spin.center,
                            d.q,      d.code > 0 ? d.q : d3q19::opposite[d.q],
                            d.volume, d.offset};
          if (owner == mpi::MyProc()) {
            incoming[facet].push_back(key.At(Count(m_terms.size())));
            append(key, 0);
          } else
            outgoing[owner].push_back(key);
        }
    m_local_count = Count(m_terms.size());
    Exchange exports, imports;
    std::vector<Address> addresses;
    for (auto& peer : outgoing) {
      std::stable_sort(
          peer.begin(), peer.end(), [](auto const& a, auto const& b) {
            return std::tie(a.source, a.q) < std::tie(b.source, b.q);
          });
      exports.counts.push_back(Count(peer.size()));
      addresses.insert(addresses.end(), peer.begin(), peer.end());
      std::vector<Address>().swap(peer);
    }
    DiscoverPeers(exports, imports);
    auto const received = RouteRecords(exports, imports, addresses);
    // Build the same packet boundaries at both endpoints, using only EB2
    // data. Different directions of incidence may share one departure trace.
    std::vector<Expansion> expand;
    auto plan = [&](Exchange const& records, std::vector<Address> const& data,
                    Exchange& packet, bool sending) {
      packet.counts.resize(ranks);
      int wire = 0;
      for (int peer : records.peers) {
        int const begin = records.offsets[peer];
        int const end = begin + records.counts[peer];
        int const start = wire;
        for (int i = begin; i < end;) {
          auto const& first = data[i];
          int stop = i + 1;
          while (stop < end && data[stop].source == first.source &&
                 data[stop].q == first.q)
            ++stop;
          if (stop - i > 4) {
            if (sending) {
              // A negative wire index marks a contiguous trace packet.
              append(first, -1 - wire);
            } else {
              for (int j = i; j < stop; ++j) {
                int const slot =
                    Count(std::size_t(m_local_count) + expand.size());
                incoming[data[j].facet].push_back(data[j].At(slot));
                expand.push_back({wire, data[j].Coefficients()});
              }
            }
            wire += 4;
          } else {
            for (int j = i; j < stop; ++j, ++wire) {
              if (sending)
                append(data[j], wire);
              else
                incoming[data[j].facet].push_back(data[j].At(-1 - wire));
            }
          }
          i = stop;
        }
        packet.counts[peer] = wire - start;
      }
      packet.Prepare();
    };
    plan(exports, addresses, m_send, true);
    plan(imports, received, m_recv, false);
    Upload(expand, m_expand);
    m_local.resize(Count(std::size_t(m_local_count) + expand.size()));
    std::vector<Row> rows;
    std::vector<Hit> hits;
    for (auto const& block : blocks)
      for (auto const& stencil : block.stencils) {
        auto& list = incoming.at(stencil.facet);
        auto order = [](Contact const& a) {
          return std::tie(a.incident, a.source, a.q);
        };
        std::sort(list.begin(), list.end(), [&](auto const& a, auto const& b) {
          return order(a) < order(b);
        });
        // Discrete isotropic pressure can have a tangential projection
        // on a cut facet. Integrate the unit-density contribution once,
        // in the same canonical order as the incoming masses.
        Point rest{};
        int const begin = Count(hits.size());
        for (auto const& key : list) {
          int const q = key.incident;
          hits.push_back({key.slot,
                          {double(d3q19::cx[q]), double(d3q19::cy[q]),
                           double(d3q19::cz[q])}});
          for (int axis = 0; axis < 3; ++axis)
            rest[axis] -= 2. * key.rest_mass * hits.back().velocity[axis];
        }
        rows.push_back({begin, Count(hits.size()), stencil.normal, rest});
        incoming.erase(stencil.facet);
      }
    AMREX_ALWAYS_ASSERT(incoming.empty());
    Upload(rows, m_rows);
    Upload(hits, m_hits);
    m_rhs.resize(Count(3 * rows.size()));
  }
  void Bind(std::vector<ReflectedSourceKey> const& sources,
            std::vector<std::pair<Cell, int>> const& rows) {
    std::map<std::pair<Cell, int>, int> slots;
    for (int i = 0; i < Count(sources.size()); ++i)
      slots.emplace(
          std::make_pair(sources[i].cell, sources[i].incoming_direction), i);
    for (std::size_t i = 0; i < m_terms.size(); ++i)
      m_terms[i].source = slots.at(m_sources[i]);
    std::vector<int> departures;
    for (auto const& row : rows)
      departures.push_back(slots.at(row));
    Upload(departures, m_departures);
    m_available.resize(departures.size());
    Upload(m_terms, m_integrals);
    decltype(m_sources)().swap(m_sources);
    decltype(m_terms)().swap(m_terms);
  }
  // Use the final limited gradient, including the transport route limit,
  // to obtain a conservative lower bound for the whole departure envelope.
  Device<double> const& Available(WallStepView const& view) {
    auto const& transport = view.transport;
    AMREX_ALWAYS_ASSERT(transport.WallBounds().size() ==
                        transport.Sources().size());
    auto const* trace = transport.WallTrace().data();
    auto const* bounds = transport.WallBounds().data();
    auto const* slots = m_departures.data();
    auto* room = m_available.data();
    amrex::ParallelFor(Count(m_available.size()), [=] AMREX_GPU_DEVICE(
                                                      int i) noexcept {
      int const slot = slots[i];
      auto const* src = trace + 4L * slot;
      auto const& box = bounds[slot];
      double lower = src[0];
      for (int d = 0; d < 3; ++d)
        lower += src[d + 1] * (src[d + 1] < 0 ? box.high[d] : box.low[d]);
      room[i] = lower * (1. - 1024. * std::numeric_limits<double>::epsilon()) -
                box.floor;
    });
    return m_available;
  }
  Device<double> const& Residual(WallStepView const& view) {
    AMREX_ALWAYS_ASSERT(view.targets.size() == m_rows.size() &&
                        m_local.size() == m_local_count + m_expand.size());
    auto const* trace = view.transport.WallTrace().data();
    auto const* terms = m_integrals.data();
    auto* local = m_local.data();
    auto* send = m_send.buffer.data();
    int const count = m_local_count;
    amrex::ParallelFor(Count(m_integrals.size()),
                       [=] AMREX_GPU_DEVICE(int i) noexcept {
                         auto const& term = terms[i];
                         auto const* src = trace + 4L * term.source;
                         if (i < count)
                           local[i] = term.integral.Mass(src);
                         else if (term.wire >= 0)
                           send[term.wire] = term.integral.Mass(src);
                         else
                           for (int d = 0; d < 4; ++d)
                             send[-1 - term.wire + d] = src[d];
                       });
    if (!m_send.buffer.empty())
      amrex::Gpu::copy(amrex::Gpu::deviceToHost, m_send.buffer.begin(),
                       m_send.buffer.end(), m_send.values.begin());
    Transfer(m_send, m_recv, m_send.values.data(), m_recv.values.data(), 1);
    if (!m_recv.buffer.empty())
      amrex::Gpu::copy(amrex::Gpu::hostToDevice, m_recv.values.begin(),
                       m_recv.values.end(), m_recv.buffer.begin());
    auto const* rows = m_rows.data();
    auto const* hits = m_hits.data();
    auto const* remote = m_recv.buffer.data();
    // Materialize individual masses before the original sorted sum. No
    // partial sums cross MPI or depend on how the sources are distributed.
    if (!m_expand.empty()) {
      auto const* expansion = m_expand.data();
      amrex::ParallelFor(
          Count(m_expand.size()), [=] AMREX_GPU_DEVICE(int i) noexcept {
            auto const& term = expansion[i];
            local[count + i] = term.integral.Mass(remote + term.wire);
          });
    }
    auto const* targets = view.targets.data();
    double const volume = m_volume;
    auto* rhs = m_rhs.data();
    amrex::ParallelFor(
        Count(m_rows.size()), [=] AMREX_GPU_DEVICE(int i) noexcept {
          auto const& row = rows[i];
          Point bounce{};
#pragma unroll 1
          for (int j = row.first; j < row.last; ++j) {
            int const slot = hits[j].slot;
            double const mass = slot >= 0 ? local[slot] : remote[-1 - slot];
            for (int d = 0; d < 3; ++d)
              bounce[d] -= 2. * mass * hits[j].velocity[d];
          }
          // Terms already subtract w_q. Remove (rho_sample - 1) w_q
          // from the shear RHS only. Body pressure and base masses stay intact.
          for (int d = 0; d < 3; ++d)
            bounce[d] -= (targets[i].rho - 1.) * row.rest_impulse[d];
          double normal = 0;
          for (int d = 0; d < 3; ++d)
            normal += bounce[d] * row.normal[d];
          for (int d = 0; d < 3; ++d)
            rhs[3 * i + d] = volume * targets[i].impulse[d] -
                             (bounce[d] - normal * row.normal[d]);
        });
    return m_rhs;
  }
};
} // namespace lbm3d::ibm
#endif
