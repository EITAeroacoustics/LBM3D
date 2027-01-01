#ifndef LBM3D_SLIDING_PGRAM_LAYOUT_H_
#define LBM3D_SLIDING_PGRAM_LAYOUT_H_

#include "PgramTransit.H"
#include "PgramMotion.H"
#include <map>

// Both frames are static in native coordinates. Prepare the two sets of
// cells and the shared, reciprocal transport incidence just once.
namespace lbm3d::sliding::pgram {
struct Grid {
  int nx, ny, nz;
  AMREX_GPU_HOST_DEVICE int size() const { return nx * ny * nz; }
  AMREX_GPU_HOST_DEVICE int cell(int x, int y, int z) const {
    return x + nx / 2 + nx * (y + ny / 2 + ny * (z + nz / 2));
  }
  AMREX_GPU_HOST_DEVICE int move(int cell, int q) const {
    constexpr auto dx = d3q19::cx, dy = d3q19::cy, dz = d3q19::cz;
    int const i = cell % nx, j = (cell / nx) % ny, k = cell / (nx * ny);
    return (i + nx + dx[q]) % nx +
           nx * ((j + ny + dy[q]) % ny + ny * ((k + nz + dz[q]) % nz));
  }
  AMREX_GPU_HOST_DEVICE Vec centre(int idx) const {
    return {idx % nx + .5 - .5 * nx, (idx / nx) % ny + .5 - .5 * ny,
            idx / (nx * ny) + .5 - .5 * nz};
  }
};
struct Node {
  Vec position;
  double volume;
  int index, side, band;
};
struct Fragment {
  int inner, outer;
  double volume;
  Vec point; // In the rotor lattice. The exterior endpoint is point+c_q.
};
struct Beam {
  int first, end, q;
  double volume;
  Vec centre;
};
struct Patch {
  int first, end;
  Vec centre;
  Vec area;
  int previous = -1, next = -1;
  int edge[8]{}; // Two spokes, one inner chord, at most five outer chords.
  int ring = -1;
};
// Integral of round-to-cell-centre minus x. Subtract the mean of the
// primitive so its edge potential is periodic and has zero mean.
inline double sawAverage(double a, double b) {
  auto f = [](double t) { return t * ((.25 - t / 6) * t - 1. / 12); };
  double const x = a - std::floor(a), y = b - std::floor(b);
  if (std::floor(a) == std::floor(b))
    return (x + y) / 4 - (x * x + x * y + y * y) / 6 - 1. / 12;
  return (f(y) - f(x)) / (b - a);
}
struct Ridge {
  int a, b;
  Vec middle;
  double yx, yz, zx, zy;
};
struct Entry {
  int beam, piece;
};
struct Portion {
  double volume;
  Vec offset;
};
struct Neighbour {
  int site;
  Vec coefficient;
};
struct Row {
  int site, begin, end, gradBegin, gradEnd;
};
// Native grid indices, independent of which side owns the flow state.
struct Chord {
  int entry, exit, q, sourceIndex, targetIndex;
  double volume;
  Vec point;
};
template <class T> using Host = std::vector<T>;

enum class SlopeFit { Anchored, Volume };
struct Layout {
  Grid grid;
  Host<Node> nodes;
  Host<int> lookup;
  Host<Row> rows;
  Host<Neighbour> stencil;
  Host<Entry> entries;
  Host<Fragment> fragments;
  Host<Beam> beams;
  Host<Patch> patches;
  Host<RingBand> rings;
  Host<int> phaseCounts;
  Host<Ridge> ridges;
  Host<Response> angularMetrics, axialMetrics;
  Response bulk;
  Host<Portion> direct;
  Host<Chord> chords;
  Host<int> starts, incidents;
  double transitVolume = 0;
  int sectors = 0;
  double closure = 0, momentClosure = 0, scaledClosure = 0, minVolume = 1;
  double rawScaled = 0, negative = 0;
  int owner = -1;
  Meridian profile{};
  bool capped = false;
  int find(int idx, int side) const {
    if (owner >= 0)
      return side == owner ? lookup[idx] : -1;
    return lookup[idx + grid.size() * side];
  }

  // A domain owns every native neighbour of its sites. Face and beam
  // numbering stays shared. Only geometry, never a remote AA slot, may
  // be referenced by a through chord. Drop the setup maps before upload.
  void retain(int side) {
    AMREX_ALWAYS_ASSERT(owner == -1 && (side == 0 || side == 1) &&
                        !patches.empty());
    Host<int> local(nodes.size(), -1), address(grid.size(), -1);
    Host<Node> kept;
    Host<Row> selected;
    Host<Neighbour> support;
    Host<Entry> incidence;
    Host<Portion> complement;
    for (int i = 0; i < int(nodes.size()); ++i) {
      auto n = nodes[i];
      if (n.side != side)
        continue;
      local[i] = address[n.index] = int(kept.size());
      kept.push_back(n);
    }
    for (auto const& r : rows) {
      int const i = local[r.site];
      if (i < 0)
        continue;
      auto& n = kept[i];
      int const d = 19 * n.band;
      complement.insert(complement.end(), direct.begin() + d,
                        direct.begin() + d + 19);
      n.band = int(selected.size());
      Row row{i, int(incidence.size()), 0, int(support.size()), 0};
      incidence.insert(incidence.end(), entries.begin() + r.begin,
                       entries.begin() + r.end);
      for (int j = r.gradBegin; j < r.gradEnd; ++j) {
        auto v = stencil[j];
        v.site = local[v.site];
        AMREX_ALWAYS_ASSERT(v.site >= 0);
        support.push_back(v);
      }
      row.end = int(incidence.size());
      row.gradEnd = int(support.size());
      selected.push_back(row);
    }
    for (auto& a : fragments) {
      a.inner = local[a.inner];
      a.outer = local[a.outer];
      AMREX_ALWAYS_ASSERT((side ? a.inner : a.outer) >= 0);
    }
    if (!side) {
      Host<Response>().swap(angularMetrics);
      Host<Response>().swap(axialMetrics);
    }
    nodes.swap(kept);
    lookup.swap(address);
    rows.swap(selected);
    entries.swap(incidence);
    direct.swap(complement);
    stencil.swap(support);
    owner = side;
  }

  // A geometry-only discrete divergence. Each shared edge is applied
  // with opposite signs using a single adjacent trace. The closed end
  // must carry zero remaining flux for every velocity basis.
  void metric(Host<int> const& order, Motion const& motion) {

    // A complete rotating lattice need not carry a constant inertial
    // state exactly at finite spin. Compute its own departure - arrival
    // flux independently of all clipped links. By quarter-turn and mirror
    // symmetry the only nonzero moments through degree four are 1,y²,z²,
    // y⁴,z⁴,y²z². A nine-point cubature reproduces all of them.
    long double volume = 0, m2 = 0, m4 = 0, m22 = 0;
    for (auto const& a : nodes)
      if (a.side) {
        auto const p = grid.centre(a.index);
        double const y = p.y * p.y, z = p.z * p.z, v = a.volume;
        volume += v;
        m2 += v * y;
        m4 += v * y * y;
        m22 += v * y * z;
      }
    double const d = std::sqrt(double(m4 / m2));
    double const diagonal = double(m22 / (4 * volume * d * d * d * d));
    double const axis = double(m2 / (2 * volume * d * d)) - 2 * diagonal;
    for (int j = -1; j <= 1; ++j)
      for (int k = -1; k <= 1; ++k) {
        double const w = j && k   ? diagonal
                         : j || k ? axis
                                  : 1 - 4 * (axis + diagonal);
        for (int q = 1; q < 19; ++q)
          bulk.link(motion, Vec{0, j * d, k * d} + displacement(q) * .5, q, w);
      }
    // Each panel's response is consumed once, then replaced in place by
    // its angular prefix. The axial prefix is common to the whole ring.
    angularMetrics.resize(patches.size());
    axialMetrics.resize(order.size());
    for (int f = 0; f < int(patches.size()); ++f) {
      auto const& panel = patches[f];
      for (int j = panel.first; j < panel.end; ++j) {
        auto const& b = beams[j];
        for (int k = b.first; k < b.end; ++k) {
          auto const& v = fragments[k];
          Vec const m =
              grid.centre(nodes[v.inner].index) + displacement(b.q) * .5;
          angularMetrics[f].link(motion, m, b.q, v.volume);
        }
      }
    }
    // Assign each panel its own cone volume. Only the part with zero
    // surface integral can be represented by antisymmetric edge fluxes.
    for (int f = 0; f < int(patches.size()); ++f) {
      auto const& a = patches[f];
      angularMetrics[f].removeSweep(motion, a.centre, a.area);
      angularMetrics[f].add(-dot(a.centre, a.area) / 3, bulk);
    }
    for (auto const& h : chords) {
      Vec const m = grid.centre(h.sourceIndex) + displacement(h.q) * .5;
      angularMetrics[h.exit].link(motion, m, h.q, h.volume);
      angularMetrics[h.entry].link(motion, m, h.q, -h.volume);
    }
    Response axial{};
    for (int k : order) {
      Response mean{}, prefix{}, offset{};
      int const first = rings[k].first, n = rings[k].count;
      for (int i = first; i < first + n; ++i)
        mean.add(1. / n, angularMetrics[i]);
      // Accumulate in units of one outer sector. Both rings use the
      // same flux per shared subedge, including changes of resolution.
      axial.add(double(n) / sectors, mean);
      int next = patches[patches[first].next].ring;
      axialMetrics[k].add(double(sectors) / std::max(n, rings[next].count),
                          axial);
      for (int i = first; i < first + n; ++i) {
        prefix.add(1., angularMetrics[i]);
        prefix.add(-1., mean);
        angularMetrics[i] = prefix;
        offset.add(1. / n, prefix);
      }
      for (int i = first; i < first + n; ++i)
        angularMetrics[i].add(-1., offset);
    }
    for (auto const& c : axial.value)
      if (!(std::max({std::abs(c.m), std::abs(c.x), std::abs(c.y),
                      std::abs(c.z), std::abs(c.l)}) < 1.e-9))
        throw std::runtime_error("rotation metric does not close");
    axialMetrics[order.back()] = {};
  }

  void connect(RevolutionMesh const& mesh) {
    using Key = std::array<double, 6>;
    std::map<Key, int> edges;
    for (int i = 0; i < int(patches.size()); ++i) {
      auto const& panel = mesh.panels[i];
      auto const& f = panel.vertices;
      AMREX_ALWAYS_ASSERT(f.size() <= std::size(patches[i].edge));
      bool const reverse =
          dot(cross(f[1] - f[0], f[2] - f[0]), panel.plane.normal) < 0;
      for (std::size_t k = 0; k < f.size(); ++k) {
        auto a = f[k], b = f[(k + 1) % f.size()];
        if (reverse)
          std::swap(a, b);
        auto const it = edges.find({b.x, b.y, b.z, a.x, a.y, a.z});
        if (it != edges.end()) {
          int const id = it->second;
          ridges[id - 1].b = i;
          patches[i].edge[k] = -id;
          edges.erase(it);
        } else {
          auto const d = b - a;
          double const y = sawAverage(a.y, b.y), z = sawAverage(a.z, b.z);
          ridges.push_back(
              {i, -1, (a + b) * .5, y * d.z, -y * d.x, z * d.x, -z * d.y});
          int const id = int(ridges.size());
          edges.emplace(Key{a.x, a.y, a.z, b.x, b.y, b.z}, id);
          patches[i].edge[k] = id;
        }
      }
    }
    if (!edges.empty())
      throw std::runtime_error("unpaired surface edge");
  }

  // Bound the interior with the analytic generating curve before clipping.
  void sites(RevolutionMesh const& mesh) {
    lookup.assign(2 * grid.size(), -1);
    for (int idx = 0; idx < grid.size(); ++idx) {
      auto pos = grid.centre(idx);
      amrex::IntVect const iv(int(std::floor(pos.x)), int(std::floor(pos.y)),
                              int(std::floor(pos.z)));
      Moments exterior{};
      auto v = mesh.cell(iv, &exterior);
      if (!(v.volume >= 0 && exterior.volume >= 0 &&
            std::abs(v.volume + exterior.volume - 1) <= 2.e-13))
        throw std::runtime_error("invalid Pgram cut volume");
      // Preserve the smaller part and its own first moment. Subtracting
      // two nearly equal absolute moments destroys sliver centroids.
      if (v.volume > exterior.volume)
        v = {1 - exterior.volume, pos - exterior.first};
      else
        exterior = {1 - v.volume, pos - v.first};
      for (int side = 0; side < 2; ++side) {
        double vol = side ? v.volume : exterior.volume;
        if (vol == 0)
          continue;
        Vec p = (side ? v.first : exterior.first) / vol;
        if (!(std::abs(p.x - pos.x) <= .500001 &&
              std::abs(p.y - pos.y) <= .500001 &&
              std::abs(p.z - pos.z) <= .500001))
          throw std::runtime_error("Pgram centroid outside cell");
        lookup[idx + grid.size() * side] = int(nodes.size());
        nodes.push_back({p, vol, idx, side, -1});
        minVolume = std::min(minVolume, vol);
      }
    }
  }

  // Differentiate the cell means in their native frame. Keep only face or
  // edge neighbours and use their actual fluid centroids, including caps.
  // The same compact stencil serves every direction at a cut site.
  // The volume fit includes the central cell and eliminates a free
  // intercept by centring the normal equations. Only the slope is used.
  // Reconstruct about the original cell mean to conserve its integral.
  void gradient(int site, SlopeFit fit) {
    bool const freeIntercept = fit == SlopeFit::Volume;
    Node const a = nodes[site];
    int const first = int(stencil.size());
    Vec xx{}, yy{}, zz{}, firstMoment{};
    double volume = a.volume;
    for (int q = 1; q < 19; ++q) {
      int j = find(grid.move(a.index, q), a.side);
      if (j < 0)
        continue;
      auto const b = nodes[j];
      Vec d = b.position - a.position;
      if (std::abs(d.x) > grid.nx * .5)
        d.x += d.x > 0 ? -grid.nx : grid.nx;
      double const w = freeIntercept ? b.volume : b.volume / dot(d, d);
      if (freeIntercept) {
        volume += w;
        firstMoment = firstMoment + d * w;
      }
      xx = xx + d * (w * d.x);
      yy = yy + d * (w * d.y);
      zz = zz + d * (w * d.z);
      stencil.push_back({j, d * w});
    }
    Vec mean{};
    if (freeIntercept) {
      mean = firstMoment / volume;
      xx = xx - firstMoment * mean.x;
      yy = yy - firstMoment * mean.y;
      zz = zz - firstMoment * mean.z;
    }
    double const det = dot(xx, cross(yy, zz));
    if (!(det > 1.e-10))
      throw std::runtime_error("Pgram gradient has deficient rank");
    for (int j = first; j < int(stencil.size()); ++j) {
      auto& t = stencil[j].coefficient;
      if (freeIntercept)
        t = t - mean * nodes[stencil[j].site].volume;
      t = (cross(yy, zz) * t.x + cross(zz, xx) * t.y + cross(xx, yy) * t.z) /
          det;
    }
  }

  Layout(Grid g, Meridian curve, int pitch, bool paired, double spin = 0,
         Phase rule = Phase::Integrated, int pole = 1,
         SlopeFit fit = SlopeFit::Anchored, bool localRings = false)
      : grid(g), sectors(pitch) {
    if (!paired) {
      lookup.assign(2 * g.size(), -1);
      for (int idx = 0; idx < g.size(); ++idx) {
        lookup[idx] = idx;
        nodes.push_back({grid.centre(idx), 1., idx, 0, -1});
      }
      return;
    }
    if (!curve.shape || curve.radius + 2 > g.nx * .5 ||
        curve.maxRadius() + 2 > std::min(g.ny, g.nz) * .5)
      throw std::invalid_argument(
          "Pgram flow requires a closed interface with room for its stencil");
    profile = curve;
    capped = !curve.smooth();
    if (localRings && (curve.shape != 2 || rule != Phase::Midpoint ||
                       fit != SlopeFit::Volume))
      throw std::invalid_argument(
          "Ring sampling requires the incident midpoint cylinder");
    RevolutionMesh const mesh(curve, pitch, pole, localRings);
    rings = mesh.rings;
    for (auto& band : rings) {
      if (band.count == pitch)
        continue;
      auto it = std::find(phaseCounts.begin(), phaseCounts.end(), band.count);
      band.phase = int(it - phaseCounts.begin());
      if (it == phaseCounts.end())
        phaseCounts.push_back(band.count);
    }
    sites(mesh);
    std::map<int, Host<Entry>> incidence;
    for (int i = 0; i < int(mesh.panels.size()); ++i) {
      auto const& panel = mesh.panels[i];
      int const start = int(beams.size());
      for (int q = 1; q < 19; ++q) {
        int const first = int(fragments.size());
        Moments tot{};
        mesh.intersections(i, q, [&](amrex::IntVect iv, Moments m) {
          int const a = g.cell(iv[0], iv[1], iv[2]);
          int const rotor = find(a, 1), stator = find(g.move(a, q), 0);
          if (rotor < 0 || stator < 0)
            throw std::runtime_error("missing Pgram endpoint");
          Entry const entry{int(beams.size()), int(fragments.size())};
          incidence[rotor].push_back(entry);
          incidence[stator].push_back(entry);
          fragments.push_back({rotor, stator, m.volume, m.first / m.volume});
          tot += m;
        });
        if (tot.volume > 0)
          beams.push_back({first, int(fragments.size()), q, tot.volume,
                           tot.first / tot.volume});
      }
      if (start == int(beams.size()))
        throw std::runtime_error("empty Pgram panel");
      patches.push_back({start, int(beams.size()), panel.centre,
                         panel.plane.normal * panel.area});
    }
    // Connect bands in meridian order from pole to pole, traversing the
    // negative disk outwards and the positive disk inwards. At the axis
    // the continuation lies half a turn away. Every neighbour relation
    // is reciprocal, including the axis and the two non-smooth rims.
    int const bands = mesh.bands(0);
    int const left = curve.smooth() ? 0 : mesh.bands(-1);
    int const total = int(rings.size());
    Host<int> order;
    for (int r = 0; r < left; ++r)
      order.push_back(bands + r);
    for (int r = 0; r < bands; ++r)
      order.push_back(r);
    for (int r = total - 1; r >= bands + left; --r)
      order.push_back(r);
    for (int k = 0; k < total; ++k) {
      auto const band = rings[order[k]];
      int n = band.count;
      for (int j = 0; j < n; ++j) {
        auto& a = patches[band.first + j];
        a.ring = order[k];
        int across = band.first + (j + n / 2) % n;
        a.previous = k ? rings[order[k - 1]].neighbour(j, n) : across;
        a.next = k + 1 < total ? rings[order[k + 1]].neighbour(j, n) : across;
      }
    }
    connect(mesh);
    Host<Host<int>> visits(patches.size());
    for (auto const& h : transits(mesh)) {
      auto const& iv = h.iv;
      int const a = g.cell(iv[0], iv[1], iv[2]);
      int const l = find(a, 0), r = find(g.move(a, h.q), 0);
      if (l < 0 || r < 0)
        throw std::runtime_error("short chord missing exterior endpoint");
      chords.push_back({h.entry, h.exit, h.q, a, g.move(a, h.q),
                        h.amount.volume, h.amount.first / h.amount.volume});
      transitVolume += h.amount.volume;
      visits[h.exit].push_back(int(chords.size()));
      visits[h.entry].push_back(-int(chords.size()));
    }
    starts.push_back(0);
    for (auto const& v : visits) {
      incidents.insert(incidents.end(), v.begin(), v.end());
      starts.push_back(int(incidents.size()));
    }
    metric(order, Motion(spin, rule));
    direct.resize(incidence.size() * 19);
    for (auto const& [k, list] : incidence) {
      auto& site = nodes[k];
      site.band = int(rows.size());
      Row row{k, int(entries.size()), 0, int(stencil.size()), 0};
      gradient(k, fit);
      row.gradEnd = int(stencil.size());
      auto* parts = direct.data() + site.band * 19;
      for (int q = 0; q < 19; ++q)
        parts[q] = {site.volume, {}};
      for (auto e : list) {
        int q = beams[e.beam].q;
        auto const& h = fragments[e.piece];
        auto& part = parts[site.side ? q : d3q19::opposite[q]];
        auto const x = site.side ? h.point : h.point + displacement(q);
        part.volume -= h.volume;
        part.offset = part.offset - (x - site.position) * h.volume;
        entries.push_back(e);
      }
      row.end = int(entries.size());
      rows.push_back(row);
    }
    for (auto const& n : nodes)
      if (n.volume < 1 && n.band < 0)
        throw std::runtime_error(
            "orphan cut cell " + std::to_string(n.side) + " at " +
            std::to_string(n.position.x) + "," + std::to_string(n.position.y) +
            "," + std::to_string(n.position.z) +
            " log10(V)=" + std::to_string(std::log10(n.volume)));
    for (auto const& row : rows) {
      Node const a = nodes[row.site];
      for (int q = 1; q < 19; ++q) {
        int const j = find(g.move(a.index, q), a.side);
        auto const b =
            j < 0 ? Node{a.position + displacement(q), 0, -1, a.side, -1}
                  : nodes[j];
        auto const src = direct[a.band * 19 + q];
        auto const dst = b.band < 0 ? Portion{b.volume, {}}
                                    : direct[b.band * 19 + d3q19::opposite[q]];
        Vec const m = src.offset - dst.offset +
                      (a.position + displacement(q) - b.position) * src.volume;
        double const e = std::abs(src.volume - dst.volume);
        closure = std::max(closure, e);
        momentClosure = std::max(
            {momentClosure, std::abs(m.x), std::abs(m.y), std::abs(m.z)});
        rawScaled = std::max(rawScaled, e / a.volume);
        if (std::min(src.volume, dst.volume) < -1.e-11 || closure > 1.e-11 ||
            momentClosure > 1.e-11)
          throw std::runtime_error(
              "Pgram direct measure open " + std::to_string(row.site) +
              " q=" + std::to_string(q) + " error=" + std::to_string(closure));
      }
    }
    // The same direct path is seen in reverse from the destination.
    // Choose the representation formed on the smaller cell. Inferring a
    // tiny arrival from a nearly full departure loses most of its digits.
    // Preserve the independently computed closure above for diagnostics.
    for (auto const& row : rows) {
      Node const a = nodes[row.site];
      for (int q = 1; q < 19; ++q) {
        int const j = find(g.move(a.index, q), a.side);
        auto& part = direct[a.band * 19 + q];
        if (j < 0) {
          scaledClosure =
              std::max(scaledClosure, std::abs(part.volume) / a.volume);
          part = {};
        } else {
          auto const b = nodes[j];
          if (b.band >= 0 &&
              (a.volume > b.volume || (a.volume == b.volume && row.site > j))) {
            auto const reverse = direct[b.band * 19 + d3q19::opposite[q]];
            scaledClosure =
                std::max(scaledClosure,
                         std::abs(part.volume - reverse.volume) / a.volume);
            part = {reverse.volume,
                    reverse.offset +
                        (b.position - displacement(q) - a.position) *
                            reverse.volume};
          }
        }
        negative = std::max(negative, -part.volume / a.volume);
      }
    }
    // A cancellation at zero measure is not a negative transport path.
    // Both directions now have the same volume. Discard only empty links,
    // including their roundoff first moments, after recording the defect.
    if (!(scaledClosure < 1.e-8 && negative < 1.e-8))
      throw std::runtime_error("relative cut volume error");
    for (auto& part : direct)
      if (part.volume <= 0)
        part = {};
  }
};

} // namespace lbm3d::sliding::pgram
#endif
