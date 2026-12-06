#ifndef LBM3D_D3Q19_H_
#define LBM3D_D3Q19_H_

#include <array>

namespace lbm3d::d3q19 {

constexpr int ndir = 19;
constexpr int weight_denominator = 36;
constexpr std::array<int, ndir> weight_numerators{12, 2, 2, 2, 2, 2, 2, 1, 1, 1,
                                                  1,  1, 1, 1, 1, 1, 1, 1, 1};
constexpr std::array<int, ndir> cx{0,  1, -1, 0, 0,  0, 0, 1, -1, 1,
                                   -1, 1, -1, 1, -1, 0, 0, 0, 0};
constexpr std::array<int, ndir> cy{0, 0, 0, 1, -1, 0, 0,  1, -1, -1,
                                   1, 0, 0, 0, 0,  1, -1, 1, -1};
constexpr std::array<int, ndir> cz{0, 0, 0,  0,  0, 1, -1, 0,  0, 0,
                                   0, 1, -1, -1, 1, 1, -1, -1, 1};
constexpr std::array<int, ndir> opposite{0, 2,  1,  4,  3,  6,  5,  8,  7, 10,
                                         9, 12, 11, 14, 13, 16, 15, 18, 17};

constexpr bool ValidStencil() {
  int weight_sum = 0;
  for (int q = 0; q < ndir; ++q) {
    int const other = opposite[q];
    if (other < 0 || other >= ndir || opposite[other] != q ||
        cx[other] != -cx[q] || cy[other] != -cy[q] || cz[other] != -cz[q] ||
        weight_numerators[other] != weight_numerators[q] ||
        weight_numerators[q] <= 0) {
      return false;
    }
    int const speed_squared = cx[q] * cx[q] + cy[q] * cy[q] + cz[q] * cz[q];
    if ((q == 0 && speed_squared != 0) ||
        (q != 0 && (speed_squared == 0 || speed_squared > 2))) {
      return false;
    }
    int const expected_weight =
        speed_squared == 0 ? 12 : (speed_squared == 1 ? 2 : 1);
    if (weight_numerators[q] != expected_weight) {
      return false;
    }
    for (int p = 0; p < q; ++p) {
      if (cx[p] == cx[q] && cy[p] == cy[q] && cz[p] == cz[q]) {
        return false;
      }
    }
    weight_sum += weight_numerators[q];
  }
  return weight_sum == weight_denominator;
}
static_assert(ValidStencil(), "AA requires a valid D3Q19 stencil");

} // namespace lbm3d::d3q19

#endif
