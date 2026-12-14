#ifndef LBM3D_TESTS_WALL_SAMPLING_H_
#define LBM3D_TESTS_WALL_SAMPLING_H_
#include "EbWallSampling.H"
namespace lbm3d::tests {
using preprocess::WallSample;
using preprocess::WallSampling;
// Resolve source indices after ownership is known. Only local compact slots
// are used in the online gather; the portable sample stores global cells.
struct WallGather {
  struct Link {
    std::size_t slot;
    double weight;
  };
  std::vector<WallSample::Cell> sources;
  std::vector<Link> links;
  std::vector<std::size_t> offsets{0};
  explicit WallGather(std::vector<WallSample> const& rows) {
    std::map<case_io::CellIndex, std::size_t> slots;
    for (auto const& row : rows) {
      for (int i = 0; i < row.count; ++i) {
        auto const& entry = row.support[i];
        auto const& c = entry.cell;
        auto const [it, added] =
            slots.emplace(case_io::CellIndex{c[0], c[1], c[2]}, sources.size());
        if (added)
          sources.push_back(c);
        links.push_back({it->second, entry.weight});
      }
      offsets.push_back(links.size());
    }
  }
  double Interpolate(std::size_t row, std::vector<double> const& values) const {
    double value = 0;
    for (auto j = offsets[row]; j < offsets[row + 1]; ++j)
      value += links[j].weight * values[links[j].slot];
    return value;
  }
};

} // namespace lbm3d::tests
#endif
