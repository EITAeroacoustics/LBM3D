#ifndef LBM3D_OUTPUT_MASK_H_
#define LBM3D_OUTPUT_MASK_H_

#include <SurfelPackage.H>
#include <AMReX_Box.H>
#include <algorithm>
#include <map>
#include <cmath>
#include <cstdint>

namespace lbm3d {
struct CellMask {
  double fraction = 1.;
  std::uint8_t kind = 3;
};

// The run already validated these records. Cache sparse data only for
// requested blocks, so intersecting slices share the same geometry.
class OutputMask {
public:
  explicit OutputMask(std::string directory)
      : m_directory(std::move(directory)) {}
  void ReleaseLevel(int level) {
    std::erase_if(m_records, [level](auto const& item) {
      return item.first.first == level;
    });
  }
  std::vector<CellMask> Slice(int level, int id, amrex::Box const& valid,
                              amrex::Box const& region, double volume) {
    if (m_directory.empty())
      return {};
    auto [it, inserted] = m_records.try_emplace({level, id});
    if (inserted)
      it->second = ReadRefinedSurfelFluidCells(m_directory, level, id);
    if (it->second.empty())
      return {};
    std::vector<CellMask> result(region.numPts());
    for (auto const& fluid : it->second) {
      amrex::IntVect iv(fluid.cell);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          valid.contains(iv) && fluid.volume >= 0 &&
              fluid.volume <= volume * (1. + 1.e-12),
          "Invalid EB2 output volume or cell.");
      if (!region.contains(iv))
        continue;
      auto& cell = result[region.index(iv)];
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(cell.kind == 3,
                                       "Duplicate EB2 output cell.");
      cell.kind = fluid.volume > 0 ? 2 : 1;
      cell.fraction = std::min(1., fluid.volume / volume);
    }
    return result;
  }

private:
  std::string m_directory;
  std::map<std::pair<int, int>, std::vector<SurfelFluidCellData>> m_records;
};
} // namespace lbm3d
#endif
