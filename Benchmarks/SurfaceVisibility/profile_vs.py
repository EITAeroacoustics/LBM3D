"""Instrument a temporary CPU copy of 9c5f43d6 SurfaceSupport.cpp."""

import hashlib

COUNT = """tables patches rows entries obstacles bytes_peak indexed fans fits candidates
rays endpoint segments invalid visited empty interval_out solid bare tested_cells
indexed_cells fallback fan_visits self disabled aabb aabb_out slab slab_out guard
excluded blocks hits clear skipped_tris""".split()
TIME = """build gather exchange index patch indexfans fitrows
affine visible walk segment lookup interval fanloop box slabs dot exact""".split()

HEADER = r"""
namespace {
using VNum = unsigned long long;
inline VNum VClock() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct VMetric { VNum n=0, ns=0; };
struct VStats {
@FIELDS@
};
static thread_local VStats vp;
static thread_local unsigned vrng=1;
static thread_local unsigned vseq=0;
inline unsigned VDraw() {
  vrng ^= vrng<<13;
  vrng ^= vrng>>17;
  vrng ^= vrng<<5;
  return vrng & 255;
}
struct VScope {
  VMetric* m;
  VNum t;
  explicit VScope(VMetric& metric, bool active=true)
    : m(active ? &metric : nullptr), t(active ? VClock() : 0) {}
  void end() {
    if (m) {
      m->ns += VClock()-t;
      ++m->n;
      m=nullptr;
    }
  }
  ~VScope() { end(); }
};
struct VReport {
  bool native;
  explicit VReport(bool n) : native(n) {
    vp={};
    vrng=0x87654321u ^ (unsigned(pd::MyProc())*0xa711dau) ^ ++vseq;
    if (!vrng) vrng=1;
  }
  ~VReport() {
    VNum blank[1024];
    for (auto& x : blank) {
      auto const a=VClock();
      x=VClock()-a;
    }
    std::sort(blank,blank+1024);
    std::fprintf(stderr, "VS4 rank=%d ranks=%d native=%d seq=%u tick_min=%llu tick_p50=%llu tick_p95=%llu @FMT@ VS4END\n",
       pd::MyProc(),pd::NProcs(),int(native),vseq,blank[0],blank[512],blank[972],
       @ARGS@);
  }
};
} // namespace
"""


def transform(s: str) -> str:
    fields = [f"  VNum {k}=0;" for k in COUNT] + [f"  VMetric {k};" for k in TIME]
    args = {k: "vp." + k for k in COUNT}
    args.update({k + "_" + u: f"vp.{k}.{u}" for k in TIME for u in ["n", "ns"]})
    header = (
        HEADER.replace("@FIELDS@", "\n".join(fields))
        .replace("@FMT@", " ".join(k + "=%llu" for k in args))
        .replace("@ARGS@", ",\n       ".join(args.values()))
    )

    def edit(a, b):
        nonlocal s
        if s.count(a) != 1:
            raise ValueError(f"changed anchor {a!r}")
        s = s.replace(a, b)

    def after(a, b):
        edit(a, a + "\n  " + b)

    def before(a, b):
        edit(a, b + "\n  " + a)

    before("#include <ArchiveCollectives.H>", "#include <chrono>")
    after("using Point = FitPoint;", header)
    after(
        'BL_PROFILE("LBM.BuildSurfaceSupport");',
        "VReport report(layout.native!=nullptr); VScope build_time(vp.build); vp.tables=facets.size();",
    )
    after('BL_PROFILE("LBM.GatherSurfaceObstacles");', "VScope gather_time(vp.gather);")
    after(
        'BL_PROFILE("LBM.ExchangeSurfaceGeometry");',
        "VScope exchange_time(vp.exchange);",
    )
    line = "ObstacleIndex const index(obstacles, boxes);"
    edit(
        line,
        "vp.obstacles=obstacles.size(); VScope t_index(vp.index);\n  "
        + line
        + "\n  t_index.end();",
    )
    before(
        "Patch patch(valid, cells,",
        "++vp.patches; vp.rows+=box.facets.size(); VScope t_patch(vp.patch);",
    )
    after(
        "              layout.native != nullptr);",
        """t_patch.end();
  vp.indexed+=!patch.fans.empty();
  vp.fans+=patch.fans.size();
  vp.bytes_peak=std::max<VNum>(vp.bytes_peak,
        patch.starts.capacity()*sizeof(std::size_t)+patch.fans.capacity()*sizeof(Fan));""",
    )
    after("void IndexFans() {", "VScope t_fans(vp.indexfans);")
    after(
        "             std::vector<Offset>& offsets, FacetProjection const* projections) {",
        "VScope t_rows(vp.fitrows);",
    )
    after(
        "auto fit = [&](amrex::Box const& candidates) {",
        "++vp.fits; vp.candidates+=candidates.numPts();",
    )
    before(
        "return AffineWeights(points, weights);",
        "VScope t_affine(vp.affine, VDraw()<16);",
    )
    before(
        "table.weights.insert(table.weights.end(), weights.begin(), weights.end());",
        "vp.entries+=weights.size();",
    )

    # A ray receives one timer family. Common unclocked path has no child clocks.
    line = "amrex::IntVect const& end, std::uint64_t origin) const {"
    after(
        line,
        """++vp.rays;
    auto run = [&](auto tag) {
      constexpr int M=decltype(tag)::value;
      VScope t_visible(vp.visible,M==1);
      return VWalk<M>(source,direction,end,origin);
    };
    switch (VDraw()) {
    case 0: return run(std::integral_constant<int,1>{});
    case 1: return run(std::integral_constant<int,2>{});
    case 2: return run(std::integral_constant<int,3>{});
    case 3: return run(std::integral_constant<int,4>{});
    case 4: return run(std::integral_constant<int,5>{});
    default: return run(std::integral_constant<int,0>{});
    }
  }
  template<int M>
  bool VWalk(Point const& source, Point const& direction,
             amrex::IntVect const& end, std::uint64_t origin) const {""",
    )
    edit(
        "if (blocks[extent.index(end)])\n      return false;",
        """if (blocks[extent.index(end)]) {
      ++vp.endpoint;
      return false;
    }
    ++vp.segments;
    VScope t_seg(vp.segment,M==3);""",
    )
    after(
        "Segment const segment(source, direction, end);",
        "t_seg.end(); vp.invalid+=!segment.valid; VScope t_walk(vp.walk,M==2);",
    )
    before(
        "auto cell = blocks[extent.index(iv)];",
        "++vp.visited; VScope t_lookup(vp.lookup,M==4);",
    )
    edit(
        "if (!cell)\n        continue;",
        """t_lookup.end();
      if (!cell) { ++vp.empty; continue; }
      VScope t_interval(vp.interval,M==3);""",
    )
    edit(
        """if (exit <= enter + 1.e-12)
        continue;
      if (cell->solid || cell->triangles.empty())
        return false;""",
        """t_interval.end();
      if (exit <= enter + 1.e-12) { ++vp.interval_out; continue; }
      if (cell->solid) { ++vp.solid; return false; }
      if (cell->triangles.empty()) { ++vp.bare; return false; }
      ++vp.tested_cells;""",
    )
    after(
        "if (!fans.empty() && segment.valid) {",
        "++vp.indexed_cells; VScope t_loop(vp.fanloop,M==4);",
    )
    edit(
        """if (cell->triangles[first].facet != origin &&
              !segment.Excludes(fan, source, direction))
            for (auto i = first; i < fan.stop; ++i)
              if (cell->triangles[i].Blocks(source, direction))
                return false;""",
        """++vp.fan_visits;
          if (cell->triangles[first].facet == origin) ++vp.self;
          else if (segment.Excludes<M>(fan,source,direction)) {
            ++vp.excluded; vp.skipped_tris+=fan.stop-first;
          } else {
            for (auto i=first; i<fan.stop; ++i) {
              ++vp.blocks;
              VScope t_exact(vp.exact,M==5);
              if (cell->triangles[i].Blocks(source,direction)) { ++vp.hits; return false; }
            }
          }""",
    )
    before("for (auto const& tri : cell->triangles)", "++vp.fallback;")
    edit(
        """if (tri.facet != origin && tri.Blocks(source, direction))
          return false;
    }
    return true;""",
        """if (tri.facet != origin) {
          ++vp.blocks;
          VScope t_exact(vp.exact,M==5);
          if (tri.Blocks(source,direction)) { ++vp.hits; return false; }
        }
    }
    ++vp.clear;
    return true;""",
    )
    before("bool Excludes(Fan const& fan,", "template<int M>")
    edit(
        """if (!(fan.guard < 13.)) // Disabled fan or a bound above any possible dot.
      return false;""",
        """if (!(fan.guard < 13.)) { ++vp.disabled; return false; }
    auto check=[&] {
      ++vp.guard;
      VScope t_dot(vp.dot,M==5);
      return std::abs(Dot(ray, fan.axis)) > fan.guard;
    };
    ++vp.aabb;
    VScope t_box(vp.box,M==5);""",
    )
    edit(
        """if (low[d] > box.hi(d) || high[d] < box.lo(d))
        return std::abs(Dot(ray, fan.axis)) > fan.guard;""",
        """if (low[d] > box.hi(d) || high[d] < box.lo(d)) {
        t_box.end(); ++vp.aabb_out; return check();
      }
    t_box.end(); ++vp.slab;
    VScope t_slab(vp.slabs,M==5);""",
    )
    edit(
        "return exit + 1.e-9 < enter && std::abs(Dot(ray, fan.axis)) > fan.guard;",
        """if (exit + 1.e-9 < enter) {
      t_slab.end(); ++vp.slab_out; return check();
    }
    return false;""",
    )
    return s


def time_write(entry: str) -> str:
    """Bracket the blocking write separately, using the audited VS4.0 probe."""
    if (
        hashlib.sha256(entry.encode()).hexdigest()
        != "5135f970f4700097b9ca69ffe2b85d42bc9abe7c518288535276f2d0ca086f30"
    ):
        raise ValueError("expected VS3 preprocess.cpp")
    begin = "            if (prepared_surface)"
    end = '            resources.Report("surface_support",'
    start = "            auto vs_write = std::chrono::steady_clock::now();\n"
    report = (
        '            std::fprintf(stderr,"VSWRITE rank=%d level=%d prepared=%d seconds=%.9f\\n",'
        "amrex::ParallelDescriptor::MyProc(),level,int(prepared_surface),"
        "std::chrono::duration<double>(std::chrono::steady_clock::now()-vs_write).count());\n"
    )
    return "#include <chrono>\n#include <cstdio>\n" + entry.replace(
        begin, start + begin
    ).replace(end, report + end)
