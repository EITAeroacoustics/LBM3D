#ifndef LBM3D_WALL_SPIN_GUARD_H_
#define LBM3D_WALL_SPIN_GUARD_H_
#include "WallReturnGuard.H"
#include <PopulationReserve.H>
#include <set>

namespace lbm3d::ibm {
// Exchange a single torque bound per remote center and a minimum admissible
// factor on the way back. Keep all sums in global cell order across remaps.
class WallSpinGuard : public WallReturnGuard {
public:
  using Cell = case_io::CellIndex;
  using Point = case_io::Point3;
  using Matrix = std::array<Point, 3>;
  struct Deposit {
    int column, group;
    double volume, angular;
  };
  struct Range {
    int begin, end;
  };
  struct Influence {
    int center;
    double norm;
  };
  struct Receiver {
    int begin, end, local;
    double volume;
  };

private:
  struct Link {
    Cell from, to;
    double norm, volume;
    Matrix transfer;
  };
  Exchange m_out, m_in;
  bool m_signed = false;
  Device<Point> m_arms, m_spin;
  Device<Matrix> m_transfer;
  Device<double> m_export, m_import, m_corrected;
  amrex::Gpu::PinnedVector<double> m_outgoing, m_incoming;
  std::vector<Cell> m_receivers;
  // Compact CSR: center -> nonempty directions -> deposits. Reverse
  // lookup maps each physical outgoing direction to a unique scratch slot.
  Device<Range> m_ranges, m_segments;
  Device<int> m_direction;
  Device<Point> m_partial;
  Device<Deposit> m_deposits;
  Device<Influence> m_links;
  Device<Receiver> m_slots;
  Device<double> m_torque, m_caps, m_beta, m_loss, m_final;

public:
  WallSpinGuard(std::vector<case_io::EbBlock> const& blocks, int n,
                amrex::BoxArray const& boxes,
                amrex::DistributionMapping const& mapping)
      : WallReturnGuard(blocks, n, boxes, mapping) {
    namespace mpi = amrex::ParallelDescriptor;
    std::map<std::pair<Cell, int>, int> columns;
    for (auto const& key : Columns())
      columns.emplace(key, Count(columns.size()));
    std::map<Cell, int> centers;
    std::vector<Range> ranges, segments;
    std::vector<int> direction;

    std::vector<Deposit> deposits;
    int enabled = 0;
    for (auto const& block : blocks)
      enabled |= block.wall_sampling;
    mpi::ReduceIntMax(enabled);
    m_signed = enabled != 0;
    std::vector<Point> arms;
    std::vector<Matrix> matrices;
    std::vector<Link> local;
    int const ranks = mpi::NProcs();
    std::vector<std::vector<Link>> by_peer(ranks);
    for (auto const& block : blocks)
      AMREX_ALWAYS_ASSERT(block.wall_sampling == m_signed);
    for (auto const& block : blocks)
      for (auto const& row : block.spin) {
        int const begin = Count(segments.size());
        auto const offset = direction.size();
        direction.resize(offset + 19, -1);
        int previous = -1;
        int const index = Count(ranges.size());
        AMREX_ALWAYS_ASSERT(centers.emplace(row.center, index).second);
        for (auto const& d : row.deposits) {
          if (d.q != previous) {
            // The package is emitted in incoming q order by EbWallGuardBuilder.
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                d.q > 0 && d.q > previous && d.q < 19,
                "Unordered EB2 wall deposition directions");
            previous = d.q;
            direction[offset + d3q19::opposite[d.q]] = Count(segments.size());
            segments.push_back(
                {Count(deposits.size()), Count(deposits.size())});
          }
          int const incident = d.code < 0 ? d3q19::opposite[d.q] : d.q;
          auto const facet =
              case_io::WallFacetCell(row.center, n, std::abs(d.code));
          int const column = columns.at({facet, incident});
          if (m_signed) {
            Point arm{};
            Point const c{double(-d3q19::cx[d.q]), double(-d3q19::cy[d.q]),
                          double(-d3q19::cz[d.q])};
            for (int axis = 0; axis < 3; ++axis) {
              int const j = (axis + 1) % 3, k = (axis + 2) % 3;
              arm[axis] = d.offset[j] * c[k] - d.offset[k] * c[j];
            }
            arms.push_back(arm);
          }
          deposits.push_back(
              {column, ColumnGroups().at(column), d.volume, d.angular_norm});
          segments.back().end = Count(deposits.size());
        }
        ranges.push_back({begin, Count(segments.size())});
        for (auto const& link : row.links) {
          amrex::IntVect const cell(link.receiver);
          auto const ids = boxes.intersections(amrex::Box(cell, cell));
          AMREX_ALWAYS_ASSERT(ids.size() == 1);
          int const owner = mapping[ids.front().first];
          (owner == mpi::MyProc() ? local : by_peer[owner])
              .push_back({row.center, link.receiver, link.norm, link.volume,
                          link.transfer});
        }
      }
    Upload(ranges, m_ranges);
    Upload(segments, m_segments);
    Upload(direction, m_direction);
    m_partial.resize(segments.size());
    Upload(deposits, m_deposits);
    // Setup only. Variable-length lists of links, one per center/receiver.
    Exchange send, recv;
    send.counts.resize(ranks);
    recv.counts.resize(ranks);
    std::vector<Link> outgoing;
    for (int i = 0; i < ranks; ++i) {
      send.counts[i] = Count(by_peer[i].size());
      outgoing.insert(outgoing.end(), by_peer[i].begin(), by_peer[i].end());
    }
    MPI_Comm const comm = mpi::Communicator();
    BL_MPI_REQUIRE(MPI_Alltoall(send.counts.data(), 1, MPI_INT,
                                recv.counts.data(), 1, MPI_INT, comm));
    send.Prepare(false);
    recv.Prepare(false);
    std::vector<Link> incoming(recv.offsets.back() + recv.counts.back());
    static_assert(std::is_trivially_copyable_v<Link>);
    MPI_Datatype record;
    static_assert(std::is_standard_layout_v<Link>);
    MPI_Datatype fields;
    BL_MPI_REQUIRE(MPI_Type_contiguous(
        m_signed ? sizeof(Link) : offsetof(Link, transfer), MPI_BYTE, &fields));
    BL_MPI_REQUIRE(MPI_Type_create_resized(fields, 0, sizeof(Link), &record));
    BL_MPI_REQUIRE(MPI_Type_free(&fields));
    BL_MPI_REQUIRE(MPI_Type_commit(&record));
    BL_MPI_REQUIRE(MPI_Alltoallv(outgoing.data(), send.counts.data(),
                                 send.offsets.data(), record, incoming.data(),
                                 recv.counts.data(), recv.offsets.data(),
                                 record, comm));
    BL_MPI_REQUIRE(MPI_Type_free(&record));
    local.insert(local.end(), incoming.begin(), incoming.end());
    auto prepare = [&](Exchange& plan, Exchange const& metadata,
                       std::vector<Link> const& links) {
      for (int peer = 0; peer < ranks; ++peer) {
        std::set<Cell> unique;
        for (int k = 0; k < metadata.counts[peer]; ++k)
          unique.insert(links[metadata.offsets[peer] + k].from);
        plan.counts.push_back(Count(unique.size()));
        for (auto const& key : unique)
          plan.groups.push_back(
              centers.try_emplace(key, Count(centers.size())).first->second);
      }
      plan.Prepare();
      plan.Upload();
    };
    prepare(m_out, send, outgoing);
    prepare(m_in, recv, incoming);
    m_plan.Reserve(m_in, m_out);
    m_pending.reserve(m_plan.statuses.size());
    std::sort(local.begin(), local.end(), [](auto const& a, auto const& b) {
      return std::tie(a.to, a.from) < std::tie(b.to, b.from);
    });
    std::vector<Receiver> targets;
    std::vector<Influence> influence;
    for (auto const& link : local) {
      if (m_receivers.empty() || m_receivers.back() != link.to) {
        m_receivers.push_back(link.to);
        auto const it = centers.find(link.to);
        int const offset = Count(influence.size());
        targets.push_back({offset, offset,
                           it == centers.end() ? -1 : it->second, link.volume});
      }
      auto& target = targets.back();
      AMREX_ALWAYS_ASSERT(target.local < Count(ranges.size()) &&
                          std::abs(target.volume - link.volume) <=
                              1.e-12 * target.volume);
      if (m_signed)
        matrices.push_back(link.transfer);
      influence.push_back({centers.at(link.from), link.norm});
      target.end = Count(influence.size());
    }
    Upload(targets, m_slots);
    Upload(influence, m_links);
    m_torque.resize(centers.size());
    m_caps.resize(centers.size());
    m_loss.resize(segments.size());
    m_beta.resize(Groups().size());
    m_final.resize(m_beta.size());
    if (m_signed) {
      Upload(arms, m_arms);
      Upload(matrices, m_transfer);
      m_spin.resize(centers.size());
      m_export.resize(3 * m_out.groups.size());
      m_import.resize(3 * m_in.groups.size());
      m_outgoing.resize(m_export.size());
      m_incoming.resize(m_import.size());
      m_corrected.resize(19 * m_slots.size());
    }
  }
  std::size_t DeviceBytes() const {
    return (m_arms.size() + m_spin.size()) * sizeof(Point) +
           m_transfer.size() * sizeof(Matrix) +
           (m_export.size() + m_import.size() + m_corrected.size()) *
               sizeof(double) +
           WallReturnGuard::DeviceBytes() + m_out.DeviceBytes() +
           m_in.DeviceBytes() + m_ranges.size() * sizeof(Range) +
           m_segments.size() * sizeof(Range) +
           m_direction.size() * sizeof(int) + m_partial.size() * sizeof(Point) +
           m_deposits.size() * sizeof(Deposit) +
           m_links.size() * sizeof(Influence) +
           m_slots.size() * sizeof(Receiver) +
           (m_torque.size() + m_caps.size() + m_loss.size() + m_beta.size() +
            m_final.size()) *
               sizeof(double);
  }
  bool HasSignedTransfer() const { return m_signed; }
  // Return physical FP64 mass per receiver and q. Never write an AA slot
  // here. The caller must route to its parity-dependent owner before encoding.
  Device<double> const& Correct(Device<double> const& available,
                                Device<double> const& changes,
                                Device<double> const& base) {
    AMREX_ALWAYS_ASSERT(m_signed);
    auto const* factors = Limit(available, changes, base).data();
    auto const* values = changes.data();
    auto const* segments = m_segments.data();
    auto const* direction = m_direction.data();
    auto* partial = m_partial.data();
    auto const* ranges = m_ranges.data();
    auto const* deposits = m_deposits.data();
    auto const* arms = m_arms.data();
    auto* spin = m_spin.data();
    // Reuse the loss scratch only after both constraint passes finish.
    auto* direct = m_loss.data();
    amrex::ParallelFor(
        Count(m_segments.size()), [=] AMREX_GPU_DEVICE(int i) noexcept {
          Point torque{};
          double mass = 0.;
#pragma unroll 1
          for (int j = segments[i].begin; j < segments[i].end; ++j) {
            auto const item = deposits[j];
            double const scale = factors[item.group];
            // Reject invalid base masses, even for a zero input correction.
            double const delta = scale > 0.
                                     ? values[item.column] * scale
                                     : std::numeric_limits<double>::quiet_NaN();
            mass += item.volume * delta;
            for (int d = 0; d < 3; ++d)
              torque[d] += arms[j][d] * delta;
          }
          direct[i] = mass;
          partial[i] = torque;
        });
    // Fold direction partials in fixed order, independent of rank mapping.
    amrex::ParallelFor(Count(m_ranges.size()),
                       [=] AMREX_GPU_DEVICE(int i) noexcept {
                         Point torque{};
#pragma unroll 1
                         for (int j = ranges[i].begin; j < ranges[i].end; ++j)
                           for (int axis = 0; axis < 3; ++axis)
                             torque[axis] += partial[j][axis];
                         spin[i] = torque;
                       });
    if (!m_export.empty()) {
      auto const* from = m_out.indices.data();
      auto* out = m_export.data();
      amrex::ParallelFor(Count(m_out.groups.size()),
                         [=] AMREX_GPU_DEVICE(int i) noexcept {
                           for (int d = 0; d < 3; ++d)
                             out[3 * i + d] = spin[from[i]][d];
                         });
      amrex::Gpu::copy(amrex::Gpu::deviceToHost, m_export.begin(),
                       m_export.end(), m_outgoing.begin());
    }
    // Each remote center has exactly one owner. Exchange its signed torque
    // once per consuming rank, sharing the norm-bound routing plan.
    Transfer(m_out, m_in, m_outgoing.data(), m_incoming.data(), 3);
    if (!m_import.empty()) {
      amrex::Gpu::copy(amrex::Gpu::hostToDevice, m_incoming.begin(),
                       m_incoming.end(), m_import.begin());
      auto const* to = m_in.indices.data();
      auto const* in = m_import.data();
      amrex::ParallelFor(Count(m_in.groups.size()),
                         [=] AMREX_GPU_DEVICE(int i) noexcept {
                           for (int d = 0; d < 3; ++d)
                             spin[to[i]][d] = in[3 * i + d];
                         });
    }
    auto const* receivers = m_slots.data();
    auto const* links = m_links.data();
    auto const* matrices = m_transfer.data();
    auto const* input = base.data();
    auto* output = m_corrected.data();
    amrex::ParallelFor(Count(m_slots.size()), [=] AMREX_GPU_DEVICE(
                                                  int i) noexcept {
      auto const row = receivers[i];
      Point force{};
      // Load one 3x3 transfer at a time to bound live FP64 temporaries.
#pragma unroll 1
      for (int j = row.begin; j < row.end; ++j) {
        auto const torque = spin[links[j].center];
        for (int axis = 0; axis < 3; ++axis)
          for (int d = 0; d < 3; ++d)
            force[d] += matrices[j][axis][d] * torque[axis];
      }
      constexpr auto cx = d3q19::cx, cy = d3q19::cy, cz = d3q19::cz,
                     w = d3q19::weight_numerators;
      output[19L * i] = input[19L * i];
      for (int q = 1; q < 19; ++q) {
        double const correction =
            w[q] / 12. *
            (cx[q] * force[0] + cy[q] * force[1] + cz[q] * force[2]);
        int const slot = row.local < 0 ? -1 : direction[19L * row.local + q];
        output[19L * i + q] =
            input[19L * i + q] + (slot < 0 ? 0. : direct[slot]) + correction;
      }
    });
    return m_corrected;
  }
  auto const& FinalFactors() const { return m_final; }
#if LBM_ENABLE_TEST_HOOKS
  auto const& CorrectedMass() const { return m_corrected; }
#endif
  auto const& Receivers() const { return m_receivers; }
  // base contains uncorrected *mass*, 19 physical directions for each
  // receiver. A zero return factor is a hard failure, never an admissible step.
  Device<double> const& Limit(Device<double> const& available,
                              Device<double> const& changes,
                              Device<double> const& base) {
    AMREX_ALWAYS_ASSERT(base.size() == 19 * m_receivers.size());
    auto const* theta = Evaluate(available, changes).data();
    auto const* segments = m_segments.data();
    auto const* direction = m_direction.data();
    auto* partial = m_partial.data();
    auto const* values = changes.data();
    auto const* ranges = m_ranges.data();
    auto const* deposits = m_deposits.data();
    auto* torque = m_torque.data();
    auto* caps = m_caps.data();
    auto* loss = m_loss.data();
    int const count = Count(m_ranges.size());
    // A segment has one outgoing direction. Its loss stays in a register.
    // Reuse the first component of the signed scratch for the norm bound.
    amrex::ParallelFor(
        Count(m_segments.size()), [=] AMREX_GPU_DEVICE(int i) noexcept {
          double bound = 0., deficit = 0.;
#pragma unroll 1
          for (int j = segments[i].begin; j < segments[i].end; ++j) {
            auto const item = deposits[j];
            double const delta = values[item.column] * theta[item.group];
            bound += item.angular * ::fabs(delta);
            if (delta < 0.)
              deficit -= item.volume * delta;
          }
          partial[i][0] = bound;
          loss[i] = deficit;
        });
    amrex::ParallelFor(Count(m_caps.size()),
                       [=] AMREX_GPU_DEVICE(int i) noexcept {
                         caps[i] = 1.;
                         if (i >= count) {
                           torque[i] = std::numeric_limits<double>::max();
                           return;
                         }
                         double total = 0.;
#pragma unroll 1
                         for (int j = ranges[i].begin; j < ranges[i].end; ++j)
                           total += partial[j][0];
                         torque[i] = total;
                       });
    ExchangeMinimum(m_out, m_in, torque);
    auto const* receivers = m_slots.data();
    auto const* links = m_links.data();
    auto const* masses = base.data();
    amrex::ParallelFor(Count(m_slots.size()), [=] AMREX_GPU_DEVICE(
                                                  int i) noexcept {
      auto const row = receivers[i];
      double impulse = 0;
      double const rest = masses[19L * i];
      double cap = amrex::Math::isfinite(rest) &&
                           AvailableMass(rest, row.volume, 1. / 3.) > 0.
                       ? 1.
                       : 0.;
#pragma unroll 1
      for (int j = row.begin; j < row.end; ++j)
        impulse += links[j].norm * torque[links[j].center];
      // Keep the 18 directions sequential to bound register pressure.
#pragma unroll 1
      for (int q = 1; q < 19; ++q) {
        double const weight = (q <= 6 ? 2. : 1.) / 36.;
        int const slot = row.local < 0 ? -1 : direction[19L * row.local + q];
        double const cost =
            (slot < 0 ? 0. : loss[slot]) +
            3. * weight * (q <= 6 ? 1. : 1.4142135623730951) * impulse;
        double const mass =
            AvailableMass(masses[19L * i + q], row.volume, weight);
        if (!(mass > 0.) || !amrex::Math::isfinite(cost) ||
            !amrex::Math::isfinite(mass))
          cap = 0.;
        else if (cost > mass)
          cap = ::fmin(cap, mass / cost);
      }
      if (cap < 1.)
        for (int j = row.begin; j < row.end; ++j)
          amrex::Gpu::Atomic::Min(caps + links[j].center, cap);
    });
    // Centers start at 1 and only decrease, just like the group factors.
    ExchangeMinimum<true>(m_in, m_out, caps);
    auto* beta = m_beta.data();
    int const group_count = Count(m_beta.size());
    amrex::ParallelFor(group_count,
                       [=] AMREX_GPU_DEVICE(int i) noexcept { beta[i] = 1.; });
    amrex::ParallelFor(count, [=] AMREX_GPU_DEVICE(int i) noexcept {
      if (caps[i] < 1.)
        for (int k = ranges[i].begin; k < ranges[i].end; ++k)
          for (int j = segments[k].begin; j < segments[k].end; ++j)
            amrex::Gpu::Atomic::Min(beta + deposits[j].group, caps[i]);
    });
    ReduceGroups(beta);
    auto* result = m_final.data();
    amrex::ParallelFor(group_count, [=] AMREX_GPU_DEVICE(int i) noexcept {
      result[i] = theta[i] * beta[i];
    });
    return m_final;
  }
};
} // namespace lbm3d::ibm
#endif
