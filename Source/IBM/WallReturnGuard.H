#ifndef LBM3D_WALL_RETURN_GUARD_H_
#define LBM3D_WALL_RETURN_GUARD_H_
#include "WallGroupPlan.H"

namespace lbm3d::ibm {
// Stage between the wall response solve and the spin/writeback bound.
// Inputs: one lower bound (less arithmetic reserve) per local source/q,
// one proposed change per distinct incident facet/q, including remote ones.
// The caller supplies columns in Columns() order. No trajectory data needed.
class WallReturnGuard : public WallExchange {
  using Cell = case_io::CellIndex;
  using Key = std::pair<Cell, int>;

protected:
  std::vector<Key> m_rows, m_columns;
  std::vector<Cell> m_groups;
  std::vector<int> m_column_groups;
  Device<double> m_factors;
  WallGroupPlan m_plan;

public:
  struct Hit {
    int first, second;
  };
  struct Constraint {
    int row, begin, end, group;
  };

private:
  Device<Hit> m_hits;
  Device<Constraint> m_constraints;

public:
  WallReturnGuard(std::vector<case_io::EbBlock> const& blocks, int n,
                  amrex::BoxArray const& boxes,
                  amrex::DistributionMapping const& mapping) {
    namespace mpi = amrex::ParallelDescriptor;
    std::map<Cell, int> groups;
    std::map<Key, int> columns;
    std::vector<Constraint> checks;
    std::vector<Hit> hits;
    std::vector<int> column_groups;
    auto group = [&](Cell const& root) {
      auto [it, created] = groups.try_emplace(root, Count(groups.size()));
      if (created)
        m_groups.push_back(root);
      return it->second;
    };
    for (auto const& block : blocks) {
      AMREX_ALWAYS_ASSERT(block.wall_guard);
      std::map<Cell, Cell> labels;
      for (auto const& member : block.wall_groups)
        labels.emplace(member.facet, member.root);
      for (auto const& source : block.sources)
        for (auto const& row : source.guards) {
          int const index = Count(m_rows.size());
          m_rows.emplace_back(source.source, row.q);
          int begin = Count(hits.size()), id = -1;
          for (int record : row.contacts) {
            int const q = (Count(hits.size()) - begin) % 2
                              ? d3q19::opposite[row.q]
                              : row.q;
            auto column = [&](int code) {
              if (!code)
                return -1;
              auto const facet = case_io::WallFacetCell(source.source, n, code);
              auto const label = labels.find(facet);
              int const g =
                  group(label == labels.end() ? facet : label->second);
              if (id < 0)
                id = g;
              AMREX_ALWAYS_ASSERT(id == g);
              auto [it, created] =
                  columns.try_emplace(Key{facet, q}, Count(columns.size()));
              if (created) {
                m_columns.push_back(it->first);
                column_groups.push_back(g);
              }
              AMREX_ALWAYS_ASSERT(column_groups.at(it->second) == g);
              return it->second;
            };
            constexpr int radix = case_io::EbWallGuard::radix;
            hits.push_back({column(std::abs(record) % radix),
                            column(std::abs(record) / radix)});
            if (record < 0) {
              checks.push_back({index, begin, Count(hits.size()), id});
              begin = Count(hits.size());
              id = -1;
            }
          }
          AMREX_ALWAYS_ASSERT(id == -1);
        }
    }
    Upload(checks, m_constraints);
    Upload(hits, m_hits);
    m_column_groups = std::move(column_groups);
    // One request per remote group. The owner may itself have no sources.
    int const ranks = mpi::NProcs();
    Exchange req, own;
    req.counts.resize(ranks);
    own.counts.resize(ranks);
    std::vector<std::vector<int>> by_peer(ranks);
    for (auto const& [key, id] : groups) {
      auto const cell = amrex::coarsen(amrex::IntVect(key), n);
      auto const ids = boxes.intersections(amrex::Box(cell, cell));
      AMREX_ALWAYS_ASSERT(ids.size() == 1);
      int const peer = mapping[ids.front().first];
      if (peer != mpi::MyProc())
        by_peer[peer].push_back(id);
    }
    std::vector<Cell> outgoing;
    for (int peer = 0; peer < ranks; ++peer) {
      req.counts[peer] = Count(by_peer[peer].size());
      for (int id : by_peer[peer]) {
        req.groups.push_back(id);
        outgoing.push_back(m_groups[id]);
      }
    }
    MPI_Comm const comm = mpi::Communicator();
    BL_MPI_REQUIRE(MPI_Alltoall(req.counts.data(), 1, MPI_INT,
                                own.counts.data(), 1, MPI_INT, comm));
    req.Prepare(false);
    own.Prepare(false);
    std::vector<Cell> incoming(own.offsets.back() + own.counts.back());
    static_assert(sizeof(Cell) == 3 * sizeof(int));
    MPI_Datatype triplet;
    BL_MPI_REQUIRE(MPI_Type_contiguous(3, MPI_INT, &triplet));
    BL_MPI_REQUIRE(MPI_Type_commit(&triplet));
    BL_MPI_REQUIRE(MPI_Alltoallv(
        outgoing.data(), req.counts.data(), req.offsets.data(), triplet,
        incoming.data(), own.counts.data(), own.offsets.data(), triplet, comm));
    BL_MPI_REQUIRE(MPI_Type_free(&triplet));
    int const local_count = Count(groups.size());
    for (auto const& key : incoming)
      own.groups.push_back(group(key));
    if (ranks > 1)
      m_plan.Build(m_groups, local_count, req, own);
    m_factors.resize(groups.size());
    m_pending.reserve(m_plan.statuses.size());
  }
  std::size_t DeviceBytes() const {
    return m_factors.size() * sizeof(double) + m_hits.size() * sizeof(Hit) +
           m_constraints.size() * sizeof(Constraint) +
           m_plan.first.DeviceBytes() + m_plan.reply.DeviceBytes();
  }
  auto const& Rows() const { return m_rows; }
  auto const& Columns() const { return m_columns; }
  auto const& Groups() const { return m_groups; }
  auto const& ColumnGroups() const { return m_column_groups; }
  // The torque bound is not a unit-bounded group factor and always uses
  // the fixed-size path. Never drop a value of 1 in that exchange.
  template <bool unit_factors = false>
  void ExchangeMinimum(Exchange& send, Exchange& receive, double* factors) {
    auto const* from = send.indices.data();
    auto* buffer = send.buffer.data();
    int const count = Count(send.indices.size());
    if (count) {
      amrex::ParallelFor(count, [=] AMREX_GPU_DEVICE(int i) noexcept {
        buffer[i] = factors[from[i]];
      });
      amrex::Gpu::copy(amrex::Gpu::deviceToHost, send.buffer.begin(),
                       send.buffer.end(), send.values.begin());
    }
    if constexpr (unit_factors) {
      m_plan.Pack(send);
      Transfer(send, receive, send.values.data(), receive.values.data(), 1,
               m_plan.lengths.data(), m_plan.statuses.data());
      if (!m_plan.Restore(receive))
        return;
    } else {
      Transfer(send, receive, send.values.data(), receive.values.data(), 1);
      if (receive.values.empty())
        return;
    }
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, receive.values.begin(),
                     receive.values.end(), receive.buffer.begin());
    auto const* to = receive.indices.data();
    auto const* values = receive.buffer.data();
    amrex::ParallelFor(Count(receive.values.size()),
                       [=] AMREX_GPU_DEVICE(int i) noexcept {
                         amrex::Gpu::Atomic::Min(factors + to[i], values[i]);
                       });
  }
  void ReduceGroups(double* factors) {
    for (auto* round : {&m_plan.first, &m_plan.reply})
      if (!round->send.peers.empty() || !round->receive.peers.empty())
        ExchangeMinimum<true>(round->send, round->receive, factors);
  }
  Device<double> const& Evaluate(Device<double> const& available,
                                 Device<double> const& changes) {
    AMREX_ALWAYS_ASSERT(available.size() == m_rows.size() &&
                        changes.size() == m_columns.size());
    auto const* bounds = available.data();
    auto const* delta = changes.data();
    auto const* checks = m_constraints.data();
    auto const* hits = m_hits.data();
    auto* factors = m_factors.data();
    amrex::ParallelFor(
        Count(m_factors.size()),
        [=] AMREX_GPU_DEVICE(int i) noexcept { factors[i] = 1.; });
    amrex::ParallelFor(Count(m_constraints.size()), [=] AMREX_GPU_DEVICE(
                                                        int i) noexcept {
      auto const c = checks[i];
      double const limit = bounds[c.row];
      double prefix = 0., magnitude = 0., alpha = 1.;
      for (int j = c.begin; j < c.end; ++j) {
        auto const h = hits[j];
        double const a = delta[h.first], b = h.second < 0 ? a : delta[h.second];
        for (int side = 0; side < (h.second < 0 ? 1 : 2); ++side) {
          double const x = side ? b : a;
          double const cost = (1024. * std::numeric_limits<double>::epsilon()) *
                                  (magnitude + ::fabs(x)) -
                              (prefix + x);
          if (!(limit > 0.) || !amrex::Math::isfinite(limit) ||
              !amrex::Math::isfinite(cost))
            alpha = 0.;
          else if (cost > limit)
            alpha = ::fmin(alpha, limit / cost);
        }
        prefix += 0.5 * (a + b);
        magnitude += 0.5 * (::fabs(a) + ::fabs(b));
      }
      if (alpha < 1.)
        amrex::Gpu::Atomic::Min(factors + c.group, alpha);
    });
    ReduceGroups(factors);
    return m_factors;
  }
};
} // namespace lbm3d::ibm
#endif
