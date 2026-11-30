#ifndef LBM3D_D3Q19_H_
#define LBM3D_D3Q19_H_

#include <array>

namespace lbm3d::d3q19 {

constexpr int ndir = 19;
constexpr std::array<int, ndir> weight_numerators{
    12, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
constexpr std::array<int, ndir> cx{
    0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0};
constexpr std::array<int, ndir> cy{
    0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1};
constexpr std::array<int, ndir> cz{
    0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1};
constexpr std::array<int, ndir> opposite{
    0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17};

constexpr bool SymmetricRestWeights() {
  for (int q = 0; q < ndir; ++q) {
    if (weight_numerators[q] != weight_numerators[opposite[q]]) {
      return false;
    }
  }
  return true;
}
static_assert(SymmetricRestWeights(),
              "AA shifted populations require equal opposite weights");

} // namespace lbm3d::d3q19

#endif
