"""Generate the VS4.3 nonempty-cell bitmap trial with VS3 fallback."""


def _once(s, old, new):
    if s.count(old) != 1:
        raise ValueError("review VS3 anchor: " + old[:80])
    return s.replace(old, new)


# Allocate one frame for the current facet/candidate box, rebuilt on retry.
# A cell-centred width-seven window fits the existing three-cell halo.
_BITMAP = """
struct Reuse {
  static constexpr int width = 7;
  amrex::IntVect base;
  bool active = false;
  std::uint64_t occupied[width];

  Reuse(Point const& p, amrex::Box const& box, amrex::Box const& extent,
        std::vector<Obstacle const*> const& blocks, bool native)
      : base(box.smallEnd()) {
    if (!native || !box.ok() || !extent.contains(box))
      return;
    amrex::IntVect center;
    for (int d = 0; d < 3; ++d) {
      center[d] = int(std::floor(p[d]));
      if (box.length(d) > width)
        return;
    }
    if (!box.contains(center))
      return;
    active = true;

    // One byte per y row. A set bit also records missing, solid and bare cells.
    for (int z = 0; z < box.length(2); ++z) {
      std::uint64_t mask = 0;
      for (int y = 0; y < box.length(1); ++y) {
        auto first = extent.index(amrex::IntVect(base[0], base[1]+y, base[2]+z));
        for (int x = 0; x < box.length(0); ++x)
          mask |= std::uint64_t(blocks[first+x] != nullptr) << (8*y + x);
      }
      occupied[z] = mask;
    }
  }
};
static_assert(sizeof(Reuse) <= 8192);

"""

_WALK_LIST = """
    // Intersect all rows at once per z plane. Lowest set bit is x-fast.
    auto const& base = reuse->base;
    auto prefix = [](int n) { return (std::uint64_t(1) << n) - 1; };
    auto xs = prefix(hi[0] - base[0] + 1) ^ prefix(lo[0] - base[0]);
    auto ys = prefix(8 * (hi[1] - base[1] + 1)) ^ prefix(8 * (lo[1] - base[1]));
    auto keep = (xs * 0x01010101010101ULL) & ys;
    for (int z = lo[2]; z <= hi[2]; ++z) {
      auto bits = reuse->occupied[z - base[2]] & keep;
      while (bits) {
        int bit = std::countr_zero(bits);
        bits &= bits - 1;
        amrex::IntVect iv(base[0] + (bit & 7), base[1] + (bit >> 3), z);
"""


def transform(s: str) -> str:
    begin = s.index("  bool Visible(")
    original = s[begin : s.index("\n};", begin)]
    fast = _once(
        original,
        "std::uint64_t origin) const {",
        """std::uint64_t origin,
               Reuse const* reuse = nullptr) const {
    if (!reuse || !reuse->active)
      return VS3Visible(source, direction, end, origin);""",
    )
    s = _once(s, "#include <algorithm>", "#include <algorithm>\n#include <bit>")
    fast = _once(
        fast,
        """    for (amrex::BoxIterator it(amrex::Box(lo, hi)); it.ok(); ++it) {
      auto const& iv = it();
      auto cell = blocks[extent.index(iv)];
      if (!cell)
        continue;
""",
        _WALK_LIST + "        auto cell = blocks[extent.index(iv)];\n",
    )
    fast = _once(fast, "    }\n    return true;", "      }\n    }\n    return true;")
    s = _once(
        s,
        "struct Patch {",
        _BITMAP + "struct Patch {\n  bool native;",
    )
    s = _once(
        s,
        "      : extent(amrex::grow(box, density_ghost_cells)),",
        "      : native(filter), extent(amrex::grow(box, density_ghost_cells)),",
    )
    s = _once(
        s, original, original.replace("bool Visible(", "bool VS3Visible(") + "\n" + fast
    )
    s = _once(
        s,
        "      points.clear();",
        "      points.clear();\n      Reuse const reuse(p, candidates, patch.extent, patch.blocks, patch.native);",
    )
    return _once(
        s,
        "patch.Visible(p, delta, iv, f.subcell_id)",
        "patch.Visible(p, delta, iv, f.subcell_id, &reuse)",
    )
