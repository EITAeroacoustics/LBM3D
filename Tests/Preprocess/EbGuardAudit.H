#ifndef LBM3D_EB_GUARD_AUDIT_H_
#define LBM3D_EB_GUARD_AUDIT_H_
#include <EbPackage.H>
#include <AMReX_Print.H>
#include <AMReX_ParallelDescriptor.H>
#include <cmath>
#include <iomanip>
#include <map>
#include <set>

namespace lbm3d::tests {
// Serial test on a private V23 package. The same contact impulse error
// becomes a larger stress error when divided by a very small A*dt.
// Count decades of summed contact volume / (A*dt), without reading a
// solution or assigning an acceptance threshold to this geometric proxy.
inline void AuditContactScale(std::vector<case_io::EbBlock> const& blocks,
                              int n, double dx) {
  AMREX_ALWAYS_ASSERT(amrex::ParallelDescriptor::NProcs() == 1 && dx > 0.);
  using Cell = case_io::CellIndex;
  std::map<Cell, double> volumes;
  for (auto const& block : blocks)
    for (auto const& spin : block.spin)
      for (auto const& dep : spin.deposits) {
        auto const cell =
            case_io::WallFacetCell(spin.center, n, std::abs(dep.code));
        volumes[cell] += dep.volume;
      }
  auto const facets = volumes.size();
  AMREX_ALWAYS_ASSERT(facets > 0);
  struct Bin {
    int count = 0;
    double area = 0., peak = 0.;
  };
  std::map<int, Bin> bins;
  for (auto const& block : blocks)
    for (auto const& row : block.stencils) {
      auto const it = volumes.find(row.facet);
      AMREX_ALWAYS_ASSERT(it != volumes.end());
      double const a = row.area * dx * dx;
      double const ratio = it->second / (a * dx);
      AMREX_ALWAYS_ASSERT(std::isfinite(ratio) && ratio > 0.);
      auto& bin = bins[int(std::floor(std::log10(ratio)))];
      ++bin.count;
      bin.area += a;
      bin.peak = std::max(bin.peak, ratio);
      volumes.erase(it);
    }
  AMREX_ALWAYS_ASSERT(volumes.empty());
  for (auto const& [power, bin] : bins)
    amrex::Print() << std::setprecision(17)
                   << "WALL_CONTACT_SCALE decade=" << power
                   << " facets=" << bin.count << " area=" << bin.area
                   << " peak=" << bin.peak << "\n";
}

// On one rank count exact connected facets. On multiple ranks only report
// owner-local counts and remote dependencies, never gather the graph.
inline void AuditWallGuards(std::vector<case_io::EbBlock> const& blocks,
                            amrex::BoxArray const& boxes,
                            amrex::DistributionMapping const& mapping, int n) {
  namespace mpi = amrex::ParallelDescriptor;
  using Cell = case_io::CellIndex;
  std::map<Cell, Cell> parent;
  auto root = [&](Cell cell) {
    while (parent.at(cell) != cell) {
      parent.at(cell) = parent.at(parent.at(cell));
      cell = parent.at(cell);
    }
    return cell;
  };
  amrex::Long deposits = 0, links = 0, remote_links = 0;
  amrex::Long rows = 0, singles = 0, chains = 0, hits = 0, cross = 0,
              remote = 0, bytes = 0, guarded = 0;
  std::map<Cell, int> owners;
  std::set<std::pair<Cell, int>> requests;
  for (auto const& block : blocks) {
    if (!block.wall_guard)
      continue;
    ++guarded;
    bytes += 16 + 24 * block.wall_groups.size();
    for (auto const& spin : block.spin) {
      bytes += 28 + 24 * spin.deposits.size() + 28 * spin.links.size();
      deposits += spin.deposits.size();
      links += spin.links.size();
      for (auto const& link : spin.links) {
        auto const cell = amrex::IntVect(link.receiver);
        auto const ids = boxes.intersections(amrex::Box(cell, cell));
        if (mapping[ids.front().first] != mpi::MyProc())
          ++remote_links;
      }
    }
    for (auto const& source : block.sources) {
      bytes += 8;
      for (auto const& row : source.guards) {
        ++rows;
        bytes += 60 + 4 * row.contacts.size();
        int depth = 0;
        Cell first{};
        for (int record : row.contacts) {
          int const packed = std::abs(record);
          constexpr int radix = case_io::EbWallGuard::radix;
          if (!depth && record < 0)
            ++singles;
          else {
            if (!depth)
              ++chains;
            ++hits;
          }
          bool start = depth == 0;
          for (int code : {packed % radix, packed / radix}) {
            if (!code)
              continue;
            auto key = case_io::WallFacetOffset(code);
            for (int d = 0; d < 3; ++d)
              key[d] += source.source[d] * n;
            parent.try_emplace(key, key);
            if (start)
              first = key;
            start = false;
            auto a = root(first), b = root(key);
            parent.at(std::max(a, b)) = std::min(a, b);
            auto [it, created] = owners.try_emplace(key, -1);
            if (created) {
              auto const cell = amrex::coarsen(amrex::IntVect(key), n);
              auto const ids = boxes.intersections(amrex::Box(cell, cell));
              AMREX_ALWAYS_ASSERT(ids.size() == 1);
              it->second = ids.front().first;
            }
            if (it->second != block.box_id)
              ++cross;
            if (mapping[it->second] != mpi::MyProc()) {
              ++remote;
              requests.emplace(key, depth % 2 ? d3q19::opposite[row.q] : row.q);
            }
          }
          depth = record < 0 ? 0 : depth + 1;
        }
      }
    }
  }
  amrex::Long peak = bytes, needed = requests.size();
  for (auto* value : {&rows, &singles, &chains, &hits, &cross, &remote, &bytes,
                      &guarded, &needed})
    mpi::ReduceLongSum(*value);
  mpi::ReduceLongMax(peak);
  mpi::ReduceLongSum(deposits);
  mpi::ReduceLongSum(links);
  mpi::ReduceLongSum(remote_links);
  if (!guarded)
    return;
  AMREX_ALWAYS_ASSERT(guarded == boxes.size() && rows > 0);
  amrex::Print() << "guard rows=" << rows << " singles=" << singles
                 << " chains=" << chains << " hits=" << hits
                 << " cross=" << cross << " remote=" << remote
                 << " requests=" << needed << " bytes=" << bytes
                 << " deposits=" << deposits << " links=" << links
                 << " remote_links=" << remote_links << " peak=" << peak
                 << "\n";
  if (mpi::NProcs() == 1) {
    // Reconstruct the graph from contact incidence independently of the
    // labels written by the potentially multi-rank preprocessor.
    for (auto const& block : blocks) {
      std::map<Cell, Cell> labels;
      for (auto const& member : block.wall_groups)
        labels.emplace(member.facet, member.root);
      std::set<Cell> used;
      for (auto const& source : block.sources)
        for (auto const& row : source.guards)
          for (int code : row.contacts) {
            constexpr int radix = case_io::EbWallGuard::radix;
            for (int id : {std::abs(code) % radix, std::abs(code) / radix}) {
              if (!id)
                continue;
              auto const key = case_io::WallFacetCell(source.source, n, id);
              if (root(key) != key) {
                AMREX_ALWAYS_ASSERT(labels.at(key) == root(key));
                used.insert(key);
              }
            }
          }
      AMREX_ALWAYS_ASSERT(used.size() == labels.size());
    }
    std::map<Cell, int> sizes;
    int largest = 0, multi = 0;
    for (auto const& item : parent) {
      int size = ++sizes[root(item.first)];
      if (size == 2)
        ++multi;
      largest = std::max(largest, size);
    }
    amrex::Print() << "groups facets=" << parent.size()
                   << " count=" << sizes.size() << " multi=" << multi
                   << " largest=" << largest << "\n";
  }
}
} // namespace lbm3d::tests
#endif
