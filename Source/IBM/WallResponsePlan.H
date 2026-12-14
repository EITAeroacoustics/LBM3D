#ifndef LBM3D_WALL_RESPONSE_PLAN_H_
#define LBM3D_WALL_RESPONSE_PLAN_H_
#include "WallGather.H"
#include <algorithm>
#include <bitset>

namespace lbm3d::ibm {
// Only initialization resolves global addresses. Inputs follow local stencil
// order, results follow the incident facet/direction order of WallReturnGuard.
class WallResponsePlan : private WallGather {
public:
  using Cell = case_io::CellIndex;
  struct Row {
    int begin, length, matrix;
  };
  struct Column {
    // Offset into the local solution, or -1 minus a received wire offset.
    int offset;
    bool scalar;
    case_io::Point3 projection;
    AMREX_GPU_DEVICE AMREX_FORCE_INLINE double
    Evaluate(double const* source) const noexcept {
      if (scalar)
        return source[0];
      double sum = 0.;
      for (int j = 0; j < 3; ++j)
        sum += projection[j] * source[j];
      return sum;
    }
  };

private:
  std::size_t m_input_size = 0;
  Gather m_residual;
  Exchange m_send, m_recv;
  Device<Row> m_rows;
  Device<Column> m_columns, m_pack;
  Device<double> m_inverse, m_solution, m_values;

public:
  WallResponsePlan(std::vector<case_io::EbBlock> const& blocks, int n,
                   amrex::BoxArray const& boxes,
                   amrex::DistributionMapping const& mapping,
                   std::vector<std::pair<Cell, int>> const& columns) {
    auto owner = [&](Cell const& facet) {
      auto const cell = amrex::coarsen(amrex::IntVect(facet), n);
      auto const ids = boxes.intersections(amrex::Box(cell, cell));
      AMREX_ALWAYS_ASSERT(ids.size() == 1);
      return mapping[ids.front().first];
    };
    auto key = [](Cell const& c, int q) { return Key{c[0], c[1], c[2], q}; };
    std::map<Key, int> local;
    std::map<Key, Column> owned;
    std::map<Cell, Cell> roots;
    std::vector<std::pair<Key, int>> residual;
    std::vector<Row> rows;
    std::vector<double> inverse;
    for (auto const& block : blocks) {
      AMREX_ALWAYS_ASSERT(block.wall_sampling);
      for (auto const& s : block.stencils) {
        auto const inserted =
            local.emplace(key(s.facet, 0), Count(local.size()));
        AMREX_ALWAYS_ASSERT(inserted.second);
      }
      for (auto const& member : block.wall_groups)
        roots.emplace(member.facet, member.root);
      for (auto const& group : block.responses) {
        Count(3 * (rows.size() + group.members.size()));
        int const begin = Count(rows.size()), matrix = Count(inverse.size()),
                  length = 3 * Count(group.members.size());
        inverse.insert(inverse.end(), group.inverse.begin(),
                       group.inverse.end());
        Count(inverse.size());
        for (auto const& member : group.members) {
          residual.emplace_back(key(member.facet, 0), owner(member.facet));
          for (auto const& col : member.columns) {
            auto const inserted = owned.emplace(
                key(member.facet, col.q),
                Column{3 * Count(rows.size()), false, col.projection});
            AMREX_ALWAYS_ASSERT(inserted.second);
          }
          int const offset = Count(rows.size()) - begin;
          rows.push_back(
              {3 * begin, length,
               group.inverse.empty() ? -1 : matrix + 3 * offset * length});
        }
      }
    }
    BuildGather(m_residual, local, residual, 3);
    // Each rank already has one guard column per (facet,q). Collapse those
    // requests into a single direction mask per remote member, not per root:
    // different members of a coupled solve have distinct 3-vectors.
    namespace mpi = amrex::ParallelDescriptor;
    int const ranks = mpi::NProcs();
    std::map<std::pair<int, Cell>, std::map<int, int>> needs;
    std::vector<Column> project(columns.size());
    for (int i = 0; i < Count(columns.size()); ++i) {
      auto const& [facet, q] = columns[i];
      auto const it = roots.find(facet);
      int const rank = owner(it == roots.end() ? facet : it->second);
      if (rank == mpi::MyProc())
        project[i] = owned.at(key(facet, q));
      else {
        AMREX_ALWAYS_ASSERT(q > 0 && q < 19);
        auto const inserted = needs[{rank, facet}].emplace(q, i);
        AMREX_ALWAYS_ASSERT(inserted.second);
      }
    }
    struct Request {
      Cell facet;
      unsigned mask;
    };
    Exchange requests, imports, reply, coefficients;
    requests.counts.resize(ranks);
    coefficients.counts.resize(ranks);
    m_recv.counts.resize(ranks);
    std::vector<Request> outgoing;
    std::vector<int> remote_columns;
    int wire = 0;
    for (auto const& [address, directions] : needs) {
      auto const& [rank, facet] = address;
      ++requests.counts[rank];
      bool const scalar = directions.size() <= 3;
      unsigned mask = 0;
      for (auto const& [q, slot] : directions) {
        mask |= 1u << q;
        project[slot] = {-1 - wire, scalar, {}};
        if (scalar)
          ++wire;
        else {
          ++coefficients.counts[rank];
          remote_columns.push_back(slot);
        }
      }
      outgoing.push_back({facet, mask});
      int const width = scalar ? Count(directions.size()) : 3;
      m_recv.counts[rank] += width;
      if (!scalar)
        wire += 3;
    }
    DiscoverPeers(requests, imports);
    auto const received = RouteRecords(requests, imports, outgoing);
    std::vector<Column> pack;
    std::vector<case_io::Point3> projections;
    reply.counts.resize(ranks);
    m_send.counts.resize(ranks);
    for (int peer : imports.peers) {
      std::size_t const begin = pack.size(), first = projections.size();
      for (int i = 0; i < imports.counts[peer]; ++i) {
        auto const& request = received[imports.offsets[peer] + i];
        bool const scalar = std::bitset<19>(request.mask).count() <= 3;
        int member = -1;
        for (int q = 1; q < 19; ++q) {
          if (!(request.mask & (1u << q)))
            continue;
          auto const& column = owned.at(key(request.facet, q));
          if (scalar) {
            pack.push_back(column);
          } else {
            member = column.offset;
            projections.push_back(column.projection);
          }
        }
        if (!scalar) {
          AMREX_ALWAYS_ASSERT(member >= 0);
          for (int j = 0; j < 3; ++j)
            pack.push_back({member + j, true, {}});
        }
      }
      m_send.counts[peer] = Count(pack.size() - begin);
      reply.counts[peer] = Count(projections.size() - first);
    }
    // Transfer the V20 projection coefficients just once, only to ranks
    // that project locally. Both endpoints derived these counts from masks.
    reply.Prepare(false);
    coefficients.Prepare(false);
    auto const imported = RouteRecords(reply, coefficients, projections);
    AMREX_ALWAYS_ASSERT(imported.size() == remote_columns.size());
    for (std::size_t i = 0; i < imported.size(); ++i)
      project[remote_columns[i]].projection = imported[i];
    m_send.Prepare();
    m_recv.Prepare();
    AMREX_ALWAYS_ASSERT(m_recv.buffer.size() == std::size_t(wire));
    Upload(pack, m_pack);
    Upload(rows, m_rows);
    Upload(project, m_columns);
    Upload(inverse, m_inverse);
    m_values.resize(project.size());
    m_solution.resize(3 * rows.size());
    m_input_size = Count(3 * local.size());
  }
  std::size_t DeviceBytes() const {
    return m_residual.DeviceBytes() + m_send.DeviceBytes() +
           m_recv.DeviceBytes() + m_pack.size() * sizeof(Column) +
           m_rows.size() * sizeof(Row) + m_columns.size() * sizeof(Column) +
           (m_inverse.size() + m_solution.size() + m_values.size()) *
               sizeof(double);
  }
  // Most recent RHS, in local response group/member order before inversion.
  auto const& OrderedResidual() const { return m_residual.output; }
  std::size_t RemoteScalars() const {
    return m_residual.recv.buffer.size() + m_recv.buffer.size();
  }
  Device<double> const& Apply(Device<double> const& residual) {
    AMREX_ALWAYS_ASSERT(residual.size() == m_input_size);
    Fetch<3>(m_residual, residual.data());
    auto const* rhs = m_residual.output.data();
    auto const* rows = m_rows.data();
    auto const* inverse = m_inverse.data();
    auto* x = m_solution.data();
    amrex::ParallelFor(Count(m_solution.size()),
                       [=] AMREX_GPU_DEVICE(int i) noexcept {
                         auto const row = rows[i / 3];
                         if (row.matrix < 0) {
                           x[i] = rhs[i];
                           return;
                         }
                         double sum = 0.;
                         int const start = row.matrix + (i % 3) * row.length;
      // Avoid speculative loads of a long FP64 matrix row.
#pragma unroll 1
                         for (int j = 0; j < row.length; ++j)
                           sum += inverse[start + j] * rhs[row.begin + j];
                         x[i] = sum;
                       });
    if (!m_pack.empty()) {
      auto const* pack = m_pack.data();
      auto* out = m_send.buffer.data();
      amrex::ParallelFor(Count(m_pack.size()),
                         [=] AMREX_GPU_DEVICE(int i) noexcept {
                           auto const& col = pack[i];
                           out[i] = col.Evaluate(x + col.offset);
                         });
      amrex::Gpu::copy(amrex::Gpu::deviceToHost, m_send.buffer.begin(),
                       m_send.buffer.end(), m_send.values.begin());
    }
    Transfer(m_send, m_recv, m_send.values.data(), m_recv.values.data(), 1);
    if (!m_recv.values.empty())
      amrex::Gpu::copy(amrex::Gpu::hostToDevice, m_recv.values.begin(),
                       m_recv.values.end(), m_recv.buffer.begin());
    auto const* columns = m_columns.data();
    auto const* remote = m_recv.buffer.data();
    auto* values = m_values.data();
    amrex::ParallelFor(
        Count(m_columns.size()), [=] AMREX_GPU_DEVICE(int i) noexcept {
          auto const& col = columns[i];
          auto const* src =
              col.offset >= 0 ? x + col.offset : remote + (-1 - col.offset);
          values[i] = col.Evaluate(src);
        });
    return m_values;
  }
};
} // namespace lbm3d::ibm
#endif
