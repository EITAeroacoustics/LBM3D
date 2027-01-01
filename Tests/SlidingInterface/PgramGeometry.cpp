// Standalone host checks. Compare with analytic integrals and separately
// verify reciprocity and partition closure, independently of AA and LBM.
#include <PgramGeometry.H>
#include <array>
#include <map>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
using namespace lbm3d::sliding::pgram;

void check(std::string const& name, Moments a, Moments b, double scale = 1) {
  auto close = [scale](double x, double y) {
    return std::abs(x - y) <= 128 * std::numeric_limits<double>::epsilon() *
                                  std::max(scale, std::abs(y));
  };
  if (!(a.volume >= 0 && close(a.volume, b.volume) &&
        close(a.first.x, b.first.x) && close(a.first.y, b.first.y) &&
        close(a.first.z, b.first.z))) {
    std::cerr << std::setprecision(17) << name << " observed " << a.volume
              << ' ' << a.first.x << ' ' << a.first.y << ' ' << a.first.z
              << " expected " << b.volume << ' ' << b.first.x << ' '
              << b.first.y << ' ' << b.first.z << '\n';
    throw std::runtime_error("Pgram geometry mismatch");
  }
}

Moments difference(Moments a, Moments b) {
  return {a.volume - b.volume, a.first - b.first};
}

void closure(std::string const& name, Sweep const& s) {
  Moments sum = s.direct;
  for (std::size_t i = 0; i < s.hit.size(); ++i) {
    if (!(s.twice[i].volume >= 0 &&
          s.twice[i].volume <= s.hit[i].volume + 1.e-15))
      throw std::runtime_error(name + " invalid second crossing");
    sum += s.hit[i];
  }
  check(name + " closure", sum, s.fluid);
}

// Inclusion-exclusion on the positive octant simplex x+y+z <= r.
// Its volume is r^3/6 and its centroid is (r/4,r/4,r/4).
Moments diagonal(double r) {
  if (r >= 3)
    return {1, {.5, .5, .5}};
  Moments m;
  for (int x = 0; x < 2; ++x)
    for (int y = 0; y < 2; ++y)
      for (int z = 0; z < 2; ++z) {
        int const k = x + y + z;
        double const t = std::max(0., r - k);
        double const v = (k % 2 ? -1 : 1) * t * t * t / 6;
        m += {v, Vec{x + t / 4, y + t / 4, z + t / 4} * v};
      }
  return m;
}

void partialCells() {
  auto const c = box({}, {1, 1, 1});
  for (double r : {0., 1., 1.5, 2., 3.}) {
    auto cut = c;
    clip(cut, {{1, 1, 1}, r});
    check("diagonal r=" + std::to_string(r), moments(cut), diagonal(r));
  }
  // A fixed absolute error tolerance would allow complete loss of the
  // tiny tetrahedron. Scale both volume and first moment by their sizes.
  double const t = std::ldexp(1., -16);
  auto cut = c;
  clip(cut, {{1, 1, 1}, t});
  check("tiny tetrahedron", moments(cut), diagonal(t), 0);
  cut = c;
  clip(cut, {{-1, 0, 0}, t - 1});
  check("thin layer", moments(cut), {t, {t * (1 - .5 * t), t / 2, t / 2}}, 0);
  check("constant box", moments(box({-2, 3, -1}, {1, 5, 4})),
        {30, {-15, 120, 45}});
}

void planarSweep() {
  Vec const lo{-2, 3, 1}, n{1, 1, 1}, unit{1, 1, 1};
  auto const c = box(lo, lo + unit);
  Moments const full = translated(diagonal(3), lo);
  for (double r : {0., .25, 1., 1.375, 2., 2.75, 3.}) {
    std::vector<Plane> const planes{{n, r + dot(n, lo)}};
    for (int i = -1; i <= 1; ++i)
      for (int j = -1; j <= 1; ++j)
        for (int k = -1; k <= 1; ++k) {
          if (i * j * k != 0)
            continue;
          Vec const d{double(i), double(j), double(k)};
          auto const target = box(lo + d, lo + d + unit);
          std::string const id = "r=" + std::to_string(r) +
                                 " d=" + std::to_string(i) + "," +
                                 std::to_string(j) + "," + std::to_string(k);
          for (bool exterior : {false, true}) {
            auto sweep = exterior ? splitExterior : split;
            auto const source = sweep(c, planes, d);
            auto const reverse = sweep(target, planes, -1 * d);
            auto const amount = [&](double offset) {
              auto m = translated(diagonal(offset), lo);
              return exterior ? difference(full, m) : m;
            };
            Moments const fluid = amount(r);
            double const s = dot(n, d);
            Moments const direct =
                amount(r - (exterior ? std::min(0., s) : std::max(0., s)));
            check(id + " fluid", source.fluid, fluid);
            check(id + " direct", source.direct, direct);
            check(id + " gather", source.hit[0], difference(fluid, direct));
            check(id + " target", reverse.direct, translated(direct, d));
            check(id + " second crossing", source.twice[0], {});
            closure(id + " source", source);
            closure(id + " target", reverse);
          }
        }
  }
}

// Exact common-volume reference on a polygonal surface of revolution.
// Use meridian u, signed chord v and flight time t. On a disk the half
// chord is linear in u. A sector shift is therefore a unit-Jacobian
// shear. This is not an intersection of rotated Euclidean polygons.
struct Flight {
  Vec origin, u, v, t;
  double jacobian() const { return std::abs(dot(cross(u, v), t)); }
  Vec map(Vec p) const { return origin + u * p.x + v * p.y + t * p.z; }
  Moments push(Moments m) const {
    double j = jacobian();
    return {j * m.volume, (origin * m.volume + u * m.first.x + v * m.first.y +
                           t * m.first.z) *
                              j};
  }
};

using Index = std::array<int, 3>;
using Pieces = std::map<std::pair<Index, Index>, std::pair<Moments, Moments>>;

// Split the common prism by the six native lattice coordinates. Clip
// only at the integer planes crossed by the current convex piece.
void pieces(Polyhedron const& body, Flight const& a, Flight const& b,
            Pieces& out, Index ia = {}, Index ib = {}, int axis = 0) {
  if (body.empty())
    return;
  if (axis == 6) {
    auto m = moments(body);
    if (m.volume > 0) {
      auto& z = out[{ia, ib}];
      z.first += a.push(m);
      z.second += b.push(m);
    }
    return;
  }
  auto const& f = axis < 3 ? a : b;
  int k = axis % 3;
  Vec e{double(k == 0), double(k == 1), double(k == 2)};
  Vec n{dot(e, f.u), dot(e, f.v), dot(e, f.t)};
  double lo = std::numeric_limits<double>::max(), hi = -lo;
  for (auto const& face : body)
    for (auto p : face) {
      auto v = dot(f.map(p), e);
      lo = std::min(lo, v);
      hi = std::max(hi, v);
    }
  for (int i = int(std::floor(lo)); i < hi; ++i) {
    auto part = body;
    clip(part, {n, i + 1. - dot(f.origin, e)});
    clip(part, {n * (-1.), dot(f.origin, e) - i});
    (axis < 3 ? ia : ib)[k] = i;
    pieces(part, a, b, out, ia, ib, axis + 1);
  }
}

struct Strip {
  double lo, hi, m, b;
  static constexpr double h = 3.14159265358979323846 / 120;
  Flight flight(int sector, double shift) const {
    double theta = (2 * sector + 1) * h;
    Vec e{0, std::cos(theta), std::sin(theta)}, v{0, -e.z, e.y}, x{1, 0, 0};
    // For the cylinder only the two panels straddling +y are used.
    // Their normal speeds are identical and the whole chord fits.
    return {(m ? x * 18 : e * (18 * std::cos(h))) + v * (2 * shift * b),
            (m ? e : x) + v * (2 * shift * m), v,
            m ? x * (-1.) : Vec{0, -1, 0}};
  }
  Pieces overlay(int from, int to, double shift) const {
    double width = m * hi + b;
    auto prism = box({lo, -width, 0}, {hi, width, 1});
    for (double d : {0., shift})
      for (double s : {-1., 1.})
        clip(prism, {{(2 * s * d - 1) * m, s, 0}, (1 - 2 * s * d) * b});
    Pieces result;
    auto a = flight(from, 0), c = flight(to, shift);
    pieces(prism, a, c, result);
    Moments donor{}, receiver{};
    for (auto const& item : result) {
      donor += item.second.first;
      receiver += item.second.second;
    }
    // The two chords overlap over 2(1-|shift|) B(u). Their local
    // midpoints are -shift B(u) and +shift B(u). Integrate this linear
    // width analytically, without invoking the clipper or Flight::push.
    double const mid = (lo + hi) * .5, length = hi - lo, half = m * mid + b;
    double const u = mid + m * length * length / (12 * half);
    double const v = shift * (m * u + b);
    double const exact =
        2 * half * length * (1 - std::abs(shift)) * (m ? 1. : std::cos(h));
    auto reference = [&](int j, double tangential) {
      double angle = (2 * j + 1) * h;
      double const radius = m ? u : 18 * std::cos(h);
      Vec centre{m ? 17.5 : u,
                 radius * std::cos(angle) - tangential * std::sin(angle) -
                     (m ? 0. : .5),
                 radius * std::sin(angle) + tangential * std::cos(angle)};
      return Moments{exact, centre * exact};
    };
    check("donor integrated moment", donor, reference(from, -v));
    check("receiver integrated moment", receiver, reference(to, v));
    return result;
  }
  void verify(int from, double alpha) const {
    std::map<Index, Moments> rows;
    for (int offset : {alpha < 0 ? 1 : -1, 0}) {
      double shift = -alpha - offset;
      if (std::abs(shift) == 1)
        continue;
      int to = from + offset;
      auto forward = overlay(from, to, shift);
      auto backward = overlay(to, from, -shift);
      for (auto const& [ij, z] : forward) {
        rows[ij.first] += z.first;
        auto& rev = backward[{ij.second, ij.first}];
        check("pair volume", {z.first.volume, {}}, {z.second.volume, {}});
        check("reverse donor", z.first, rev.second, 18);
        check("reverse receiver", z.second, rev.first, 18);
        backward.erase({ij.second, ij.first});
      }
      for (auto const& item : backward) {
        check("unpaired", item.second.first, {}, 18);
        check("unpaired receiver", item.second.second, {}, 18);
      }
    }
    for (auto const& [ij, z] : overlay(from, from, 0)) {
      if (ij.first != ij.second)
        check("zero phase leakage", z.first, {}, 18);
      else {
        check("row moment", rows[ij.first], z.first, 18);
        rows.erase(ij.first);
      }
    }
    for (auto const& item : rows)
      check("uncovered", item.second, {}, 18);
  }
};

void rotationalVolumes() {
  double const h = Strip::h, r = 18 * std::cos(h);
  for (double alpha : {0., .125, .5, .9375}) {
    // Fix the other native panel in turn, so that the receivers also
    // see their complete partition, not just a transposed pair.
    Strip side{-1., 0., 0., 18 * std::sin(h)};
    side.verify(0, alpha);
    if (alpha)
      side.verify(-1, -alpha);
    for (int j = 0; j < 30; ++j)
      for (int i = 0; i < 9; ++i) {
        Strip ring{r * i / 9, r * (i + 1) / 9, std::tan(h), 0};
        ring.verify(j, alpha);
        if (alpha)
          ring.verify(j, -alpha);
      }
  }
}

void rimAndChord() {
  auto const c = box({}, {1, 1, 1});
  std::vector<Plane> const rim{{{1, 0, 0}, .5}, {{0, 1, 0}, .5}};
  // x and y caps are both crossed by the endpoints. Their ownership
  // regions in the departure cell are triangular prisms, split by x=y.
  auto const inner = split(c, rim, {1, 1, 0});
  check("x cap", inner.hit[0], {.125, {1. / 24, 1. / 48, 1. / 16}});
  check("y cap", inner.hit[1], {.125, {1. / 48, 1. / 24, 1. / 16}});
  closure("rim inside", inner);
  auto const outer = splitExterior(c, rim, {1, -1, 0});
  // Entry through y=.5 requires y>.5 and x+y<=1. Every such ray
  // exits again through x=.5. Starting and ending outside is insufficient.
  Moments const triangle{.125, {1. / 48, 1. / 12, 1. / 16}};
  check("rim entry", outer.hit[1], triangle);
  check("rim exit", outer.twice[1], triangle);
  closure("rim outside", outer);
  std::vector<Plane> const slab{{{-1, 0, 0}, -.25}, {{1, 0, 0}, .75}};
  for (int i = 0; i < 2; ++i) {
    double const sign = i ? -1. : 1.;
    auto const s = splitExterior(c, slab, {.625 * sign, 0, 0});
    check("same cell first", s.hit[i],
          {.25, {.25 * (.5 - sign * .375), .125, .125}});
    check("same cell second", s.twice[i],
          {.125, {.125 * (.5 - sign * .3125), .0625, .0625}});
    closure("short chord", s);
  }
}
} // namespace

int main() {
  try {
    partialCells();
    planarSweep();
    rimAndChord();
    rotationalVolumes();
    std::cout << "Pgram geometry: partial cells, D3Q19 forward/reverse, "
                 "rim, short chord and rotating volumes passed\n";
    return 0;
  } catch (std::exception const& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
