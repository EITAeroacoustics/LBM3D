#ifndef LBM3D_EB_WALL_RESPONSE_H_
#define LBM3D_EB_WALL_RESPONSE_H_
#include "DistributedRecords.H"
#include <EbTransportData.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_ParallelDescriptor.H>
#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>

namespace lbm3d::preprocess::wall_response {
using Cell = case_io::CellIndex;
using Point = case_io::Point3;
using Response = case_io::WallResponse;
using Key = std::pair<Cell, int>;

[[noreturn]] inline void Reject(Cell const& cell, std::string const& why) {
  throw std::runtime_error(
      "EB2 wall response at facet (" + std::to_string(cell[0]) + "," +
      std::to_string(cell[1]) + "," + std::to_string(cell[2]) + "): " + why +
      ". Refine the surface region.");
}
inline Point Direction(int q) {
  return {double(d3q19::cx[q]), double(d3q19::cy[q]), double(d3q19::cz[q])};
}
template <class Array> double Dot(Array const& a, Array const& b) {
  return std::inner_product(a.begin(), a.end(), b.begin(), 0.);
}

// Orthogonalize the four weighted constraint rows with pivoting. Apply
// the same operations to the three projected right-hand sides. A dependent
// normal constraint on a flat facet is admissible if its residual vanishes.
inline Response::Member Project(Cell const& facet, Point const& normal,
                                std::map<int, double> const& volumes) {
  using Row = std::array<double, 19>;
  std::array<Row, 4> rows{};
  std::array<Point, 4> rhs{};
  Row scale{};
  for (auto [q, v] : volumes) {
    if (!(v > 0))
      Reject(facet, "invalid incident volume");
    scale[q] = std::sqrt(v * d3q19::weight_numerators[q] / 36.);
    rows[0][q] = scale[q];
    auto const c = Direction(q);
    for (int d = 0; d < 3; ++d)
      rows[d + 1][q] = -c[d] * scale[q];
  }
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      rhs[i + 1][j] = (i == j) - normal[i] * normal[j];
  auto const target = rhs;
  double const norm = std::sqrt(Dot(rows[0], rows[0]));
  int rank = 0;
  for (int i = 0; i < 4; ++i) {
    int pivot = i;
    for (int j = i + 1; j < 4; ++j)
      if (Dot(rows[j], rows[j]) > Dot(rows[pivot], rows[pivot]))
        pivot = j;
    std::swap(rows[i], rows[pivot]);
    std::swap(rhs[i], rhs[pivot]);
    double const length = std::sqrt(Dot(rows[i], rows[i]));
    if (length <= 1.e-12 * norm)
      break;
    ++rank;
    for (auto& x : rows[i])
      x /= length;
    for (auto& x : rhs[i])
      x /= length;
    for (int j = i + 1; j < 4; ++j)
      for (int pass = 0; pass < 2; ++pass) {
        double const factor = Dot(rows[j], rows[i]);
        for (int q = 1; q < 19; ++q)
          rows[j][q] -= factor * rows[i][q];
        for (int d = 0; d < 3; ++d)
          rhs[j][d] -= factor * rhs[i][d];
      }
  }
  Response::Member member{facet, {}};
  std::array<Point, 4> check{};
  for (auto [q, v] : volumes) {
    auto& x = member.columns.emplace_back(q, Point{}).projection;
    auto const c = Direction(q);
    for (int d = 0; d < 3; ++d) {
      for (int j = 0; j < rank; ++j)
        x[d] += rows[j][q] * rhs[j][d];
      x[d] *= scale[q] / v;
      check[0][d] += v * x[d];
      for (int j = 0; j < 3; ++j)
        check[j + 1][d] -= c[j] * v * x[d];
    }
  }
  for (int i = 0; i < 4; ++i)
    for (int d = 0; d < 3; ++d)
      if (!(std::abs(check[i][d] - target[i][d]) <= 1.e-10))
        Reject(facet, "unrealizable tangent impulse");
  return member;
}

// Only small connected components are dense. Partial pivoting, infinity
// condition number and an independent residual guard the stored inverse.
inline std::vector<double> Invert(Cell const& root, std::vector<double> a,
                                  int n) {
  auto const original = a;
  std::vector<double> inverse(a.size());
  for (int i = 0; i < n; ++i)
    inverse[i * n + i] = 1.;
  for (int k = 0; k < n; ++k) {
    int pivot = k;
    for (int i = k + 1; i < n; ++i)
      if (std::abs(a[i * n + k]) > std::abs(a[pivot * n + k]))
        pivot = i;
    double const diag = a[pivot * n + k];
    if (!(std::abs(diag) > 1.e-14))
      Reject(root, "singular return system");
    for (auto* data : {&a, &inverse}) {
      auto& m = *data;
      for (int j = 0; j < n; ++j) {
        std::swap(m[k * n + j], m[pivot * n + j]);
        m[k * n + j] /= diag;
      }
    }
    for (int i = 0; i < n; ++i)
      if (i != k) {
        double const factor = a[i * n + k];
        for (int j = 0; j < n; ++j) {
          a[i * n + j] -= factor * a[k * n + j];
          inverse[i * n + j] -= factor * inverse[k * n + j];
        }
      }
  }
  auto norm = [&](auto const& m) {
    double peak = 0.;
    for (int i = 0; i < n; ++i) {
      double sum = 0.;
      for (int j = 0; j < n; ++j)
        sum += std::abs(m[i * n + j]);
      peak = std::max(peak, sum);
    }
    return peak;
  };
  if (!(norm(original) * norm(inverse) <= 1.e8))
    Reject(root, "ill-conditioned return system");
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      double sum = 0;
      for (int k = 0; k < n; ++k)
        sum += original[i * n + k] * inverse[k * n + j];
      if (!(std::abs(sum - (i == j)) <= 1.e-10))
        Reject(root, "return inverse residual");
    }
  return inverse;
}

struct Group {
  std::map<Cell, Point> normals;
  std::map<Cell, std::map<int, double>> volumes;
  std::map<std::pair<Key, Key>, double> pairs;
  Response Build(Cell const& root) const {
    if (normals.empty() || normals.begin()->first != root ||
        volumes.size() != normals.size())
      Reject(root, "incomplete incident support");
    if (normals.size() > Response::max_members)
      Reject(root, "response group exceeds 64 facets");
    Response result;
    std::map<Cell, int> offset;
    for (auto const& [facet, normal] : normals) {
      if (!volumes.count(facet))
        Reject(facet, "missing incident volume");
      offset.emplace(facet, 3 * int(result.members.size()));
      result.members.push_back(Project(facet, normal, volumes.at(facet)));
    }
    if (pairs.empty() && normals.size() == 1)
      return result;
    // x = rhs + K x. Each earlier increment contributes to the incident
    // momentum of every later reflection, including returns to the same facet.
    int const n = 3 * int(normals.size());
    std::vector<double> a(n * n);
    for (int i = 0; i < n; ++i)
      a[i * n + i] = 1.;
    for (auto const& [pair, v] : pairs) {
      auto const& [early, late] = pair;
      int const col = offset.at(early.first), row = offset.at(late.first);
      auto const& columns = result.members[col / 3].columns;
      auto const it =
          std::find_if(columns.begin(), columns.end(),
                       [&](auto const& x) { return x.q == early.second; });
      if (it == columns.end())
        Reject(root, "unknown return column");
      auto const c = Direction(late.second);
      auto const& normal = normals.at(late.first);
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
          a[(row + i) * n + col + j] -=
              2 * v * (c[i] - normal[i] * Dot(normal, c)) * it->projection[j];
    }
    result.inverse = Invert(root, std::move(a), n);
    return result;
  }
};

// Each source owns its reduced deposits, not necessarily the corresponding
// stencil. Send contributions only to the root owner. Sorting by source
// before summation keeps the serialized FP64 data independent of MPI layout.
inline void Build(std::vector<case_io::EbBlock>& blocks,
                  amrex::BoxArray const& boxes,
                  amrex::DistributionMapping const& mapping, int n,
                  std::map<Cell, Cell> const& stencil_roots) {
  namespace mpi = amrex::ParallelDescriptor;
  struct Record {
    Cell root, source, first, second;
    int q, r;
    Point data;
  };
  std::map<int, case_io::EbBlock*> local;
  std::vector<std::vector<char>> send(mpi::NProcs());
  auto box = [&](Cell const& facet) {
    auto const cell = amrex::coarsen(amrex::IntVect(facet), n);
    auto const hits = boxes.intersections(amrex::Box(cell, cell));
    AMREX_ALWAYS_ASSERT(hits.size() == 1);
    return hits.front().first;
  };
  std::vector<Record> records;
  auto emit = [&](Record const& item) {
    int const owner = mapping[box(item.root)];
    if (owner == mpi::MyProc())
      records.push_back(item);
    else
      AppendRecord(send[owner], item);
  };
  for (auto& block : blocks) {
    local.emplace(block.box_id, &block);
    for (auto const& s : block.stencils)
      emit({stencil_roots.at(s.facet), s.facet, s.facet, {}, 0, 0, s.normal});
    std::map<Cell, Cell> labels;
    for (auto const& label : block.wall_groups)
      labels.emplace(label.facet, label.root);
    auto root = [&](Cell const& cell) {
      auto it = labels.find(cell);
      return it == labels.end() ? cell : it->second;
    };
    for (auto const& spin : block.spin) {
      auto key = [&](int q, int code) -> Key {
        return {case_io::WallFacetCell(spin.center, n, std::abs(code)),
                code > 0 ? q : d3q19::opposite[q]};
      };
      for (auto const& d : spin.deposits) {
        auto const [facet, q] = key(d.q, d.code);
        emit({root(facet), spin.center, facet, {}, q, 0, {d.volume, 0, 0}});
      }
      for (auto const& p : spin.returns) {
        auto const [a, q] = key(p.q, p.earlier);
        auto const [b, r] = key(p.q, p.later);
        AMREX_ALWAYS_ASSERT(root(a) == root(b));
        emit({root(a), spin.center, a, b, q, r, {p.volume, 0, 0}});
      }
    }
  }
  auto const chunks = ExchangeByteChunks(std::move(send));
  std::size_t cursor = 0;
  while (cursor < chunks.bytes.size())
    records.push_back(
        ReadRecord<Record>(chunks.bytes, cursor, chunks.bytes.size()));
  auto order = [](Record const& x) {
    return std::tie(x.root, x.source, x.first, x.q, x.second, x.r, x.data);
  };
  std::sort(records.begin(), records.end(),
            [&](auto const& a, auto const& b) { return order(a) < order(b); });
  for (std::size_t i = 0; i < records.size();) {
    auto const root = records[i].root;
    Group group;
    while (i < records.size() && records[i].root == root) {
      auto const& item = records[i++];
      if (item.q == 0) {
        if (!group.normals.emplace(item.first, item.data).second)
          Reject(root, "duplicate facet");
      } else if (item.r == 0)
        group.volumes[item.first][item.q] += item.data[0];
      else
        group.pairs[{{item.first, item.q}, {item.second, item.r}}] +=
            item.data[0];
    }
    local.at(box(root))->responses.push_back(group.Build(root));
  }
}
} // namespace lbm3d::preprocess::wall_response
#endif
