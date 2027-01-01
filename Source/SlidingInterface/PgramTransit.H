#ifndef LBM3D_SLIDING_PGRAM_TRANSIT_H_
#define LBM3D_SLIDING_PGRAM_TRANSIT_H_

#include "PgramRevolution.H"

#include <map>

namespace lbm3d::sliding::pgram {
// A single straight, transparent flight with two exterior endpoints.
// amount integrates the absolute departure position over the part of iv
// traversing entry then exit. The reverse record starts one hop farther
// along q and has translated(amount,displacement(q)) with faces swapped.
struct Transit {
  int entry, exit, q;
  amrex::IntVect iv;
  Moments amount;
};

namespace detail {
// For d fixed, the origins of rays hitting this patch in [0,1] form
// the prism spanned by the patch and its translate by -d.
inline Polyhedron backwardPrism(Surfel const& p, Vec d) {
  Face const& f = p.vertices;
  Face back;
  for (Vec x : f)
    back.push_back(x - d);
  Polyhedron body{f, back};
  for (std::size_t k = 0; k < f.size(); ++k) {
    std::size_t const j = (k + 1) % f.size();
    body.push_back({f[k], f[j], back[j], back[k]});
  }
  return body;
}

// Entry has n.d < 0. A departure must be outside its support plane
// and finish inside that half-space. Lateral planes constrain the
// crossing to this patch, including annular sectors on a common cap.
inline void intersectEntry(Polyhedron& body, Surfel const& p, Vec d) {
  clip(body, reverse(p.plane));
  clip(body, atEnd(p.plane, d));
  auto const& f = p.vertices;
  for (std::size_t k = 0; k < f.size() && !body.empty(); ++k) {
    Vec const a = f[k], b = f[(k + 1) % f.size()];
    Vec n = cross(b - a, d);
    if (dot(n, p.centre - a) > 0)
      n = n * -1;
    clip(body, {n, dot(n, a)});
  }
}
} // namespace detail

// Closed convex mesh only. Opposite normal signs on a convex boundary
// fix crossing order. For each direction bin candidate entry prisms by
// departure cell, clip each overlapping pair once, then partition the
// intersection by the actual cells. No global entry x exit table.
inline std::vector<Transit> transits(RevolutionMesh const& mesh) {
  std::vector<Transit> result;
  int const count = int(mesh.panels.size());
  for (int q = 1; q < d3q19::ndir; ++q) {
    if (q >= d3q19::opposite[q])
      continue;
    Vec const d = displacement(q);
    std::map<amrex::IntVect, std::vector<int>> bins;
    for (int g = 0; g < count; ++g) {
      auto const& entry = mesh.panels[g];
      if (dot(entry.plane.normal, d) >= 0)
        continue;
      auto const cells = bounds(detail::backwardPrism(entry, d)).cells();
      for (amrex::BoxIterator it(cells); it.ok(); ++it)
        bins[it()].push_back(g);
    }
    std::vector<int> seen(count, -1);
    for (int p = 0; p < count; ++p) {
      auto const& exit = mesh.panels[p];
      if (dot(exit.plane.normal, d) <= 0)
        continue;
      auto const prism = detail::backwardPrism(exit, d);
      auto const cells = bounds(prism).cells();
      for (amrex::BoxIterator it(cells); it.ok(); ++it) {
        auto const bin = bins.find(it());
        if (bin == bins.end())
          continue;
        for (int g : bin->second) {
          if (seen[g] == p)
            continue;
          seen[g] = p;
          Polyhedron common = prism;
          detail::intersectEntry(common, mesh.panels[g], d);
          if (common.empty())
            continue;
          auto const origins = bounds(common).cells();
          for (amrex::BoxIterator iv(origins); iv.ok(); ++iv) {
            Polyhedron piece = common;
            for (int a = 0; a < 3; ++a) {
              clip(piece, coordinate(a, iv()[a], -1));
              clip(piece, coordinate(a, iv()[a] + 1));
            }
            Moments const m = moments(piece);
            if (m.volume > 0)
              result.push_back({g, p, q, iv(), m});
          }
        }
      }
    }
  }
  return result;
}
} // namespace lbm3d::sliding::pgram

#endif
