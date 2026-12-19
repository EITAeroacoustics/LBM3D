#ifndef LBM3D_INTEGRATION_SURFACE_OBSERVER_H_
#define LBM3D_INTEGRATION_SURFACE_OBSERVER_H_

#include "IntegrationBox.H"
#include "SamplePointPlan.H"
#include "StepObserver.H"
#include <LBM3D.H>
#include <AMReX_ParallelDescriptor.H>
#include <mpi.h>
#include <algorithm>
#include <memory>
#include <AMReX_Print.H>
#include <functional>
#include <map>
#include <sstream>

namespace lbm3d::surface {
namespace points = sample_point_detail;
namespace pd = amrex::ParallelDescriptor;
using Cell = std::array<int, 4>; // global box, i, j, k

class IntegrationSurfaceSampler {
  using Levels = StepObserver::Levels;
  using Grid = std::vector<points::PointLevel>;
  struct Term {
    int slot;
    double weight;
  };
  QuadSurface box;
  int first, level = -1;
  std::vector<std::array<Term, 8>> terms;
  std::vector<Values> rows;
  std::vector<int> need, provide, in_offset, out_offset, positions, send_index;
  std::vector<points::OwnedPoint> owned;
  std::vector<std::vector<points::BoxBatch>> batches;
  amrex::Gpu::DeviceVector<points::DeviceCell> cells;
  amrex::Gpu::DeviceVector<amrex::Real> device;
  std::vector<amrex::Real> host;
  std::vector<double> incoming, outgoing;

  void Reconstruct() {
    BL_MPI_REQUIRE(MPI_Alltoallv(outgoing.data(), provide.data(),
                                 out_offset.data(), MPI_DOUBLE, incoming.data(),
                                 need.data(), in_offset.data(), MPI_DOUBLE,
                                 pd::Communicator()));
    std::string error;
    for (int i = 0; i < int(rows.size()); ++i) {
      auto& v = rows[i];
      v = {};
      for (auto t : terms[i])
        for (int c = 0; c < 4; ++c)
          v[c] += t.weight * incoming[4 * t.slot + c];
      v[4] = (v[0] - 1.) / 3.;
      if (!(v[0] > 0) || !std::all_of(v.begin(), v.end(), [](double x) {
            return std::isfinite(x);
          }))
        error = box.name + " invalid field at row " + std::to_string(first + i);
    }
    Check(error);
  }

  static void Check(std::string message) {
    int rank = message.empty() ? INT_MAX : pd::MyProc();
    pd::ReduceIntMin(rank);
    if (rank == INT_MAX)
      return;
    int length = message.size();
    pd::Bcast(&length, 1, rank);
    message.resize(length);
    pd::Bcast(message.data(), length, rank);
    throw std::runtime_error(message);
  }

  static int Locate(Grid const& grid, Point const& x) {
    for (int l = int(grid.size()) - 1; l >= 0; --l) {
      auto const& g = grid[l].geometry;
      amrex::IntVect iv;
      for (int a = 0; a < 3; ++a) {
        if (!(x[a] >= g.ProbLo(a) && x[a] < g.ProbHi(a)))
          return -1;
        iv[a] = g.Domain().smallEnd(a) +
                int(std::floor((x[a] - g.ProbLo(a)) / g.CellSize(a)));
      }
      if (grid[l].boxes.contains(iv))
        return l;
    }
    return -1;
  }

  static int Offsets(std::vector<int>& counts, std::vector<int>& offsets) {
    int n = 0;
    for (int x : counts) {
      offsets.push_back(n);
      n += 4 * x;
    }
    for (auto& x : counts)
      x *= 4;
    return n;
  }

public:
  static int SurfaceLevel(Grid const& grid, Point const& x) {
    return Locate(grid, x);
  }

  // Validate irregular cells on the owning rank only. The callback returns
  // an empty string exclusively for a complete, admissible fluid cell.
  using Exclusion = std::function<std::string(int, int, amrex::IntVect const&)>;
  IntegrationSurfaceSampler(QuadSurface surface, int layer_id,
                            SamplingWindow window, Grid const& grid,
                            Exclusion const& exclude)
      : box(std::move(surface)), need(pd::NProcs()), provide(pd::NProcs()) {
    if (window.interval <= 0 || grid.empty() || !exclude)
      throw std::invalid_argument(box.name + " invalid sampling inputs");
    int rank = pd::MyProc(), nr = pd::NProcs();
    first = box.panels * rank / nr;
    int end = box.panels * (rank + 1) / nr;
    rows.resize(end - first);
    terms.resize(rows.size());
    auto describe = [&](int row) {
      auto x = box.panel(row).center;
      std::ostringstream s;
      s.precision(17);
      s << box.name << " row " << row << " at (" << x[0] << "," << x[1] << ","
        << x[2] << ") ";
      return s.str();
    };
    level = layer_id;
    if (level < 0 || level >= int(grid.size()))
      throw std::runtime_error(describe(0) + "outside grid");
    auto const& layer = grid[level];
    auto const& g = layer.geometry;
    std::map<Cell, int> unique;
    std::string error;
    for (int row = first; row < end && error.empty(); ++row) {
      auto panel = box.panel(row);
      if (!(panel.area > 0 && std::isfinite(panel.area))) {
        error = describe(row) + "degenerate panel";
        break;
      }
      Point x = panel.center, frac{}, moment{};
      if (Locate(grid, x) != level) {
        error = describe(row) + "center outside selected level";
        break;
      }
      amrex::IntVect base;
      for (int a = 0; a < 3; ++a) {
        double u = (x[a] - g.ProbLo(a)) / g.CellSize(a) - .5;
        base[a] = g.Domain().smallEnd(a) + int(std::floor(u));
        frac[a] = u - std::floor(u);
      }
      double sum = 0;
      for (int k = 0; k < 8; ++k) {
        auto iv = base;
        double w = 1;
        Point y{};
        for (int a = 0; a < 3; ++a) {
          bool high = k & (1 << a);
          iv[a] += high;
          w *= high ? frac[a] : 1 - frac[a];
          y[a] = g.ProbLo(a) +
                 (iv[a] - g.Domain().smallEnd(a) + .5) * g.CellSize(a);
        }
        auto hits = layer.boxes.intersections(amrex::Box(iv, iv));
        if (hits.size() != 1 || Locate(grid, y) != level) {
          std::ostringstream s;
          s << describe(row) << "invalid L" << level << " support " << iv;
          error = s.str();
          break;
        }
        int id = hits.front().first;
        Cell key{id, iv[0], iv[1], iv[2]};
        auto it = unique.emplace(key, int(unique.size())).first;
        terms[row - first][k] = {it->second, w};
        sum += w;
        for (int a = 0; a < 3; ++a)
          moment[a] += w * (y[a] - x[a]);
      }
      if (!error.empty())
        break;
      for (int a = 0; a < 3; ++a)
        if (std::abs(sum - 1) > 1.e-12 ||
            std::abs(moment[a]) > 1.e-12 * g.CellSize(a))
          error = describe(row) + "invalid interpolation moments";
    }
    Check(error);
    for (auto const& entry : unique)
      ++need[layer.mapping[entry.first[0]]];
    auto comm = pd::Communicator();
    BL_MPI_REQUIRE(MPI_Alltoall(need.data(), 1, MPI_INT, provide.data(), 1,
                                MPI_INT, comm));
    int ni = Offsets(need, in_offset), no = Offsets(provide, out_offset);
    std::vector<int> request(ni), supply(no), cursor = in_offset,
                                              slots(unique.size());
    for (auto const& [key, index] : unique) {
      auto& offset = cursor[layer.mapping[key[0]]];
      slots[index] = offset / 4;
      std::copy(key.begin(), key.end(), request.begin() + offset);
      offset += 4;
    }
    for (auto& stencil : terms)
      for (auto& t : stencil)
        t.slot = slots[t.slot];
    BL_MPI_REQUIRE(MPI_Alltoallv(request.data(), need.data(), in_offset.data(),
                                 MPI_INT, supply.data(), provide.data(),
                                 out_offset.data(), MPI_INT, comm));
    // Different output ranks can request the same cell. Read it once on
    // its owner, then fan out in the original MPI request order.
    unique.clear();
    for (int i = 0; i < no; i += 4) {
      int id = supply[i];
      amrex::IntVect iv(supply[i + 1], supply[i + 2], supply[i + 3]);
      Cell key{id, iv[0], iv[1], iv[2]};
      auto [entry, inserted] = unique.emplace(key, int(unique.size()));
      send_index.push_back(entry->second);
      if (!inserted)
        continue;
      auto reason = exclude(level, id, iv);
      if (!reason.empty()) {
        std::ostringstream s;
        s << box.name << " invalid L" << level << " support " << iv << " "
          << reason;
        error = s.str();
        break;
      }
      owned.push_back({{iv[0], iv[1], iv[2]}, level, id, entry->second});
    }
    Check(error);
    // Validate the routed affine basis (1,x,y,z) including MPI slot order.
    incoming.resize(ni);
    outgoing.resize(no);
    for (int i = 0; i < no; i += 4) {
      outgoing[i] = 1.;
      for (int a = 0; a < 3; ++a)
        outgoing[i + a + 1] =
            g.ProbLo(a) +
            (supply[i + a + 1] - g.Domain().smallEnd(a) + .5) * g.CellSize(a);
    }
    Reconstruct();
    double residual = 0;
    for (int i = 0; i < int(rows.size()); ++i) {
      auto x = box.panel(first + i).center;
      residual = std::max(residual, std::abs(rows[i][0] - 1.));
      for (int a = 0; a < 3; ++a)
        residual =
            std::max(residual, std::abs(rows[i][a + 1] - x[a]) / g.CellSize(a));
    }
    Check(residual > 1.e-11 ? box.name + " routed affine reconstruction failed"
                            : "");
    amrex::AllPrint() << "FWH_PLAN " << box.name << " rank=" << rank
                      << " level=" << level << " first=" << first
                      << " rows=" << rows.size() << " supports=" << ni / 4
                      << " remote=" << (ni - need[rank]) / 4
                      << " reads=" << owned.size()
                      << " stride=" << window.interval << " affine=" << residual
                      << " panels=" << box.panels
                      << " cell_width=" << g.CellSize(0)
                      << " global_frame_bytes=" << panel_bytes * box.panels
                      << "\n";
  }

  void Initialize(Levels const& levels) {
    std::vector<points::DeviceCell> local;
    batches =
        points::BuildPointBatches(levels, std::move(owned), local, positions);
    cells.resize(local.size());
    // Convert the fan-out map from request order to device batch order.
    std::vector<int> inverse(positions.size());
    for (int i = 0; i < int(positions.size()); ++i)
      inverse[positions[i]] = i;
    for (auto& index : send_index)
      index = inverse[index];
    device.resize(4 * local.size());
    host.resize(device.size());
    if (!local.empty())
      amrex::Gpu::copy(amrex::Gpu::hostToDevice, local.begin(), local.end(),
                       cells.begin());
    amrex::Gpu::streamSynchronizeAll();
  }
  RowView Sample(Levels const& levels) {
    double time = levels.front()->Time();
    if (std::abs(time - levels[level]->Time()) >
        1.e-12 * std::max(1., std::abs(time)))
      throw std::runtime_error(box.name + " unsynchronized level");
    amrex::Gpu::streamSynchronizeAll();
    points::LaunchPointSampling(*levels[level], batches[level], cells.data(),
                                device.data(), 0, positions.size(), 4,
                                {0, 1, 2, 3});
    amrex::Gpu::streamSynchronizeAll();
    if (!host.empty())
      amrex::Gpu::copy(amrex::Gpu::deviceToHost, device.begin(), device.end(),
                       host.begin());
    for (int i = 0; i < int(send_index.size()); ++i)
      for (int c = 0; c < 4; ++c)
        outgoing[4 * i + c] = host[4 * send_index[i] + c];
    Reconstruct();
    return {box.name, first, rows.size(), rows.data()};
  }
};
} // namespace lbm3d::surface
#endif
