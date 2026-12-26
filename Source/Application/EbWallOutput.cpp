#include "SurfelRunAdapter.H"
#include <ReflectedTransportCorrection.H>
#include <GridQuery.H>
#include <MpiOffsets.H>
#include <LBM3D.H>
#include <MeshFile.H>
#include <AMReX_Print.H>
#include <algorithm>
#include <iomanip>
#include <limits>
#include <tuple>

namespace lbm3d {
namespace {
using Row = ibm::WallObservation;
namespace pd = amrex::ParallelDescriptor;
using Vector = std::array<double, 3>;

template <class Visit> void Integrated(Visit visit) {
  for (auto f : {&Row::pressure, &Row::traction, &Row::target,
                 &Row::static_force, &Row::force})
    visit(f);
}

// Merge in source order independent of MPI rank or AA phase.
void Merge(std::vector<Row>& owned) {
  std::sort(owned.begin(), owned.end(), [](Row const& a, Row const& b) {
    return std::tie(a.patch, a.source, a.partner) <
           std::tie(b.patch, b.source, b.partner);
  });
  std::size_t out = 0;
  for (auto const& r : owned) {
    if (!out || r.patch != owned[out - 1].patch) {
      owned[out++] = r;
      continue;
    }
    auto& a = owned[out - 1];
    AMREX_ALWAYS_ASSERT(a.normal == r.normal && a.velocity == r.velocity &&
                        a.density == r.density && a.friction == r.friction);
    a.area += r.area;
    Integrated([&](auto member) {
      for (int d = 0; d < 3; ++d)
        (a.*member)[d] += (r.*member)[d];
    });
  }
  owned.resize(out);
}

void Summary(int step, std::vector<Row> const& rows) {
  double lo[] = {std::numeric_limits<double>::max(),
                 std::numeric_limits<double>::max()};
  double hi[] = {0., -std::numeric_limits<double>::max(), 0., 0.};
  double sum[18]{};
  for (auto const& r : rows) {
    lo[0] = std::min(lo[0], r.yplus);
    lo[1] = std::min(lo[1], r.gradient);
    hi[0] = std::max(hi[0], r.yplus);
    hi[1] = std::max(hi[1], r.gradient);
    hi[2] = std::max(hi[2], r.root);
    sum[0] += r.area;
    sum[1] += r.area * r.yplus;
    sum[2] += r.gradient > 0 ? r.area : 0.;
    int k = 3;
    Integrated([&](auto member) {
      for (double v : r.*member)
        sum[k++] += v;
    });
    for (int d = 0; d < 3; ++d)
      hi[3] = std::max(hi[3], std::abs(r.target[d] - r.traction[d]));
  }
  pd::ReduceRealMin(lo, 2);
  pd::ReduceRealMax(hi, 4);
  pd::ReduceRealSum(sum, 18);
  AMREX_ALWAYS_ASSERT(sum[0] > 0);
  for (double v : sum)
    AMREX_ALWAYS_ASSERT(std::isfinite(v));
  amrex::Print msg;
  msg << std::setprecision(17) << "EB_WALL_SAMPLE step=" << step
      << " area=" << sum[0] << " yplus_min=" << lo[0]
      << " yplus_mean=" << sum[1] / sum[0] << " yplus_max=" << hi[0]
      << " adverse_fraction=" << sum[2] / sum[0] << " gradient_min=" << lo[1]
      << " gradient_max=" << hi[1] << " max_root=" << hi[2]
      << " max_traction_error=" << hi[3];
  int k = 3;
  for (auto name :
       {"normal", "traction", "target", "static_pressure", "force"}) {
    msg << " " << name << "=" << sum[k] << "," << sum[k + 1] << ","
        << sum[k + 2];
    k += 3;
  }
  msg << '\n';
}
} // namespace

void SurfelRunAdapter::WallRoute::Exchange(std::vector<Row>& rows,
                                           LBM3D const& finest) {
  using namespace ibm::detail;
  // The expanded jobs (including traction partners) are fixed for this run.
  // Even ranks without jobs get offsets on the first distributed sample.
  if (jobs < 0) {
    AMREX_ALWAYS_ASSERT(rows.size() <=
                        std::size_t(std::numeric_limits<int>::max()));
    jobs = int(rows.size());
    auto const& state = finest.DistributionState();
    grid::CellLookup lookup(state.boxArray());
    RankedRecords<int> destinations;
    for (int i = 0; i < jobs; ++i) {
      int const peer = lookup.Owner(rows[i].patch, state.DistributionMap());
      if (peer != pd::MyProc()) {
        destinations.emplace_back(peer, int(remote.size()));
        remote.push_back({i, 0});
      }
    }
    if (pd::NProcs() > 1) {
      std::vector<int> order;
      to = GroupByRank(std::move(destinations), order, sizeof(Row));
      for (int slot = 0; slot < to.back(); ++slot)
        remote[order[slot]].slot = slot;
      from = ReceiveOffsets(to, sizeof(Row),
                            "EB2 wall observation MPI count overflow.");
    }
  }
  AMREX_ALWAYS_ASSERT(rows.size() == std::size_t(jobs));
  if (to.empty()) // Single rank, already validated when binding the jobs.
    return;
  // Visit remote rows in source order while packing in stable peer order.
  std::vector<Row> send(remote.size());
  auto next = remote.begin();
  int kept = 0;
  for (int i = 0; i < jobs; ++i) {
    if (next != remote.end() && next->source == i) {
      send[next->slot] = rows[i];
      ++next;
    } else {
      if (kept != i)
        rows[kept] = rows[i];
      ++kept;
    }
  }
  rows.resize(kept);
  auto incoming = ExchangePayload(send, to, from);
  rows.insert(rows.end(), incoming.begin(), incoming.end());
}

void SurfelRunAdapter::WriteWallSample(
    std::vector<LBM3D const*> const& levels) {
  auto const& base = *levels.front();
  int const step = base.Step();
  auto rows = m_reflected->WallObservations();
  m_wall_route.Exchange(rows, *levels.back());
  Merge(rows);
  Summary(step, rows);
  if (m_wall_path.empty())
    return;
  bool const first = m_first_wall < 0;
  if (first) {
    AMREX_ALWAYS_ASSERT(rows.size() == m_wall_centers.size());
    m_wall_rows = NumberMeshRows(rows.size());
    m_first_wall = step;
  }
  auto const& layout = m_wall_rows;
  auto const& [n, offset, total, maximum] = layout;
  AMREX_ALWAYS_ASSERT(rows.size() == std::size_t(n));
  MeshFile file(m_wall_path, base.Time(), step, "EB2_Wall", m_first_wall);
  // Mixed XDMF polyvertices are encoded as (type, point count, index).
  file.Topology({3 * n, 3 * offset, 3 * total, 3 * maximum}, total,
                [&](auto emit) {
                  for (amrex::Long i = 0; i < n; ++i) {
                    emit(1);
                    emit(1);
                    emit(offset + i);
                  }
                });
  file.Points(layout, [&](auto emit) {
    for (auto const& r : rows) {
      auto const& x = m_wall_centers.at(r.patch);
      emit(x[0], x[1], x[2]);
    }
  });
  constexpr auto fixed = FieldLifetime::Static;
  FieldDescriptor const ijk{"ijk", H5T_NATIVE_INT32, 3, fixed};
  file.Field(ijk, layout, [&](auto emit) {
    for (auto const& r : rows)
      emit(r.patch[0], r.patch[1], r.patch[2]);
  });
  auto vector = [&](char const* name, Vector Row::* member,
                    FieldLifetime lifetime = FieldLifetime::PerFrame) {
    FieldDescriptor const descriptor{name, H5T_NATIVE_DOUBLE, 3, lifetime};
    file.Field(descriptor, layout, [&](auto emit) {
      for (auto const& r : rows) {
        auto const& v = r.*member;
        emit(v[0], v[1], v[2]);
      }
    });
  };
  auto scalar = [&](char const* name, double Row::* member,
                    FieldLifetime lifetime = FieldLifetime::PerFrame) {
    FieldDescriptor const descriptor{name, H5T_NATIVE_DOUBLE, 1, lifetime};
    file.Field(descriptor, layout, [&](auto emit) {
      for (auto const& r : rows)
        emit(r.*member);
    });
  };
  vector("normal", &Row::normal, fixed);
  scalar("area", &Row::area, fixed);
  scalar("distance_over_h", &Row::distance, fixed);
  vector("sample_velocity", &Row::velocity);
  scalar("rho", &Row::density);
  scalar("u_tau_ref", &Row::reference);
  scalar("u_tau", &Row::friction);
  scalar("yplus_ref", &Row::reference_yplus);
  scalar("yplus", &Row::yplus);
  vector("normal_force", &Row::pressure);
  vector("static_pressure_force", &Row::static_force);
  vector("shear_force", &Row::traction);
  vector("target_shear_force", &Row::target);
  vector("force", &Row::force);
  scalar("dp_ds", &Row::gradient);
  scalar("beta", &Row::beta);
  scalar("pge_blend", &Row::blend);
  scalar("root_residual", &Row::root);
  file.Publish();
  // Later frames reference the first geometry without invoking its generator.
  if (first)
    m_wall_centers.clear();
}
} // namespace lbm3d
