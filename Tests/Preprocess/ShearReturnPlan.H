#ifndef LBM3D_TESTS_SHEAR_RETURN_PLAN_H_
#define LBM3D_TESTS_SHEAR_RETURN_PLAN_H_

#include "TestCheck.H"
#include <AMReX_LUSolver.H>
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numeric>
#include <vector>

namespace lbm3d::tests {

// For a fixed wall sample and geometry, x is the two-component impulse
// correction on each facet. Earlier contacts change later incident mass:
// x = b + K x. Only the connected components of K need a solve.
class ShearReturnPlan {
public:
  using Point = std::array<double, 3>;
  using Pair = std::array<double, 2>;
  using Block = std::array<Pair, 2>;
  struct Frame {
    int facet;
    Point first, second;
    Pair Project(Point const& p) const {
      return {std::inner_product(first.begin(), first.end(), p.begin(), 0.),
              std::inner_product(second.begin(), second.end(), p.begin(), 0.)};
    }
    Point Expand(Pair const& x) const {
      Point p{};
      for (int d = 0; d < 3; ++d)
        p[d] = first[d] * x[0] + second[d] * x[1];
      return p;
    }
  };

  // Preprocessing scratch. Indices refer only to facets on repeated paths.
  struct Assembly {
    std::vector<Frame> frames;
    std::map<std::pair<int, int>, Block> blocks;
    void Add(int later, int earlier, double volume, Point const& direction,
             Point const& response) {
      auto const out = frames[later].Project(direction);
      auto const in = frames[earlier].Project(response);
      auto& block = blocks[{later, earlier}];
      for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
          block[i][j] += 2 * volume * out[i] * in[j];
    }
  };

private:
  struct Edge {
    int row, column;
    Block block;
  };
  struct Group {
    std::size_t begin, count, offset;
  };
  static constexpr int direct_limit = 8;
  std::vector<Frame> m_frames;
  std::vector<Group> m_groups;
  std::vector<double> m_inverse;
  // Large components keep sparse blocks, never a surface-sized dense matrix.
  std::vector<Edge> m_sparse;
  std::vector<Frame> m_sparse_frames;
  double m_condition = 0, m_inverse_error = 0;
  std::size_t m_max_group = 0;

  template <int N> void Factor(std::vector<Edge> const& edges, int width) {
    amrex::Array2D<double, 0, N - 1, 0, N - 1, amrex::Order::C> matrix{};
    for (int i = 0; i < N; ++i)
      matrix(i, i) = 1;
    for (auto const& e : edges)
      for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
          matrix(2 * e.row + i, 2 * e.column + j) -= e.block[i][j];
    auto const inverse = amrex::LUSolver<N, double>(matrix).invert();
    double norm = 0, inverse_norm = 0;
    for (int i = 0; i < width; ++i) {
      double a = 0, b = 0;
      for (int j = 0; j < width; ++j) {
        a += std::abs(matrix(i, j));
        b += std::abs(inverse(i, j));
        double error = i == j ? -1. : 0.;
        for (int k = 0; k < width; ++k)
          error += matrix(i, k) * inverse(k, j);
        LBM_TEST_CHECK(std::isfinite(error) && std::abs(error) < 1.e-12);
        m_inverse_error = std::max(m_inverse_error, std::abs(error));
        m_inverse.push_back(inverse(i, j));
      }
      norm = std::max(norm, a);
      inverse_norm = std::max(inverse_norm, b);
    }
    LBM_TEST_CHECK(std::isfinite(norm * inverse_norm));
    m_condition = std::max(m_condition, norm * inverse_norm);
  }

public:
  explicit ShearReturnPlan(Assembly const& input) {
    std::vector<std::vector<int>> graph(input.frames.size());
    for (auto const& entry : input.blocks) {
      auto const [i, j] = entry.first;
      graph[i].push_back(j);
      graph[j].push_back(i);
    }
    std::vector<int> local(graph.size(), -1);
    for (int start = 0; start < int(graph.size()); ++start) {
      if (local[start] >= 0)
        continue;
      std::vector<int> queue{start};
      local[start] = 0;
      for (std::size_t head = 0; head < queue.size(); ++head)
        for (int index : graph[queue[head]])
          if (local[index] < 0) {
            local[index] = int(queue.size());
            queue.push_back(index);
          }
      auto const count = queue.size();
      m_max_group = std::max(m_max_group, count);
      std::vector<Edge> edges;
      auto const begin = m_frames.size();
      for (int row : queue) {
        if (count > direct_limit)
          m_sparse_frames.push_back(input.frames[row]);
        else
          m_frames.push_back(input.frames[row]);
        for (auto it = input.blocks.lower_bound({row, 0});
             it != input.blocks.end() && it->first.first == row; ++it)
          edges.push_back({local[row], local[it->first.second], it->second});
      }
      if (count > direct_limit) {
        for (auto e : edges) {
          int const offset = int(m_sparse_frames.size() - count);
          e.row += offset;
          e.column += offset;
          m_sparse.push_back(e);
        }
      } else {
        m_groups.push_back({begin, count, m_inverse.size()});
        int const width = int(2 * count);
        if (count == 1)
          Factor<2>(edges, width);
        else if (count == 2)
          Factor<4>(edges, width);
        else if (count <= 4)
          Factor<8>(edges, width);
        else
          Factor<16>(edges, width);
      }
    }
  }

  struct Scratch {
    std::vector<Pair> base, current, next;
  };
  int Apply(std::vector<Point>& rhs, Scratch& scratch) const {
    int iterations = 0;
    if (!m_sparse.empty()) {
      auto& [base, current, next] = scratch;
      base.resize(m_sparse_frames.size());
      for (std::size_t i = 0; i < m_sparse_frames.size(); ++i)
        base[i] = m_sparse_frames[i].Project(rhs[m_sparse_frames[i].facet]);
      current = base;
      for (;;) {
        LBM_TEST_CHECK(iterations < 100);
        ++iterations;
        next = base;
        for (auto const& e : m_sparse)
          for (int d = 0; d < 2; ++d)
            next[e.row][d] += e.block[d][0] * current[e.column][0] +
                              e.block[d][1] * current[e.column][1];
        double error = 0;
        for (std::size_t i = 0; i < current.size(); ++i)
          for (int d = 0; d < 2; ++d) {
            double const delta = next[i][d] - current[i][d];
            LBM_TEST_CHECK(std::isfinite(delta));
            error = std::max(error, std::abs(delta));
            current[i][d] += 0.5 * delta;
          }
        if (error <= 1.e-14)
          break;
      }
      for (std::size_t i = 0; i < m_sparse_frames.size(); ++i)
        rhs[m_sparse_frames[i].facet] = m_sparse_frames[i].Expand(current[i]);
    }
    for (auto const& group : m_groups) {
      double input[2 * direct_limit];
      for (std::size_t i = 0; i < group.count; ++i) {
        auto const& frame = m_frames[group.begin + i];
        auto const pair = frame.Project(rhs[frame.facet]);
        input[2 * i] = pair[0];
        input[2 * i + 1] = pair[1];
      }
      auto const* row = m_inverse.data() + group.offset;
      for (std::size_t i = 0; i < group.count; ++i) {
        Pair value{};
        for (double& v : value) {
          v = std::inner_product(input, input + 2 * group.count, row, 0.);
          row += 2 * group.count;
        }
        auto const& frame = m_frames[group.begin + i];
        rhs[frame.facet] = frame.Expand(value);
      }
    }
    return iterations;
  }
  auto DirectGroups() const { return m_groups.size(); }
  auto Largest() const { return m_max_group; }
  auto SparseBlocks() const { return m_sparse.size(); }
  auto Condition() const { return m_condition; }
  auto InverseError() const { return m_inverse_error; }
  auto Bytes() const {
    return (m_frames.size() + m_sparse_frames.size()) * sizeof(Frame) +
           m_groups.size() * sizeof(Group) + m_inverse.size() * sizeof(double) +
           m_sparse.size() * sizeof(Edge);
  }
};
} // namespace lbm3d::tests
#endif
