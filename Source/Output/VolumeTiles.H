#ifndef LBM3D_VOLUME_TILES_H_
#define LBM3D_VOLUME_TILES_H_

#include "ScientificFields.H"
#include "VolumeFormat.H"
#include <ArrayCapacity.H>
#include <Moments.H>
#include <AMReX_Geometry.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <algorithm>
#include <functional>
#include <span>
#include <limits>
#include <string>

namespace lbm3d {
// VisMF v1 gathers two Real extrema per field and FAB with int offsets.
constexpr bool FitsPlotfileExtrema(std::size_t boxes) {
  return boxes <= std::numeric_limits<int>::max() /
                      (2 * GridFields{}.ComponentNames().size());
}

inline std::size_t VolumePayload(amrex::Box const& box) {
  std::size_t bytes = GridFields{}.ComponentNames().size() * sizeof(double);
  for (int d = 0; d < 3; ++d)
    bytes = ArrayCapacity::Bytes(bytes, box.length(d));
  return bytes;
}

// Plotfile retains all local FABs across levels. CGNS reuses one zone
// buffer. XDMF streams batches without expanding a block.
inline void IncludeVolumeStaging(std::size_t& bytes, VolumeFormat format,
                                 amrex::Box const& box) {
  if (format == VolumeFormat::Plotfile)
    bytes = ArrayCapacity::Sum(bytes, VolumePayload(box));
  else if (format == VolumeFormat::Cgns)
    bytes = std::max(bytes, VolumePayload(box));
}

struct VolumeLevel {
  amrex::Geometry const& geometry;
  amrex::BoxArray const& boxes;
  amrex::DistributionMapping const& mapping;
  int step;
  double time;
  std::span<int const> ids;
};

struct CellMask {
  double fraction = 1.;
  std::uint8_t kind = 3;
};

// One valid sub-box in native AMReX order. No ghosts. Empty mask spans
// mean a regular tile. All spans expire as soon as the visitor returns.
struct VolumeTile {
  int level, block;
  amrex::Box box;
  amrex::Geometry const& geometry;
  std::span<Moments const> moments;
  std::span<double const> fractions;
  std::span<std::uint8_t const> kinds;

  bool ValidSize() const {
    return moments.size() == std::size_t(box.numPts()) &&
           kinds.size() == fractions.size() &&
           (kinds.empty() || kinds.size() == moments.size());
  }

  auto Values(std::size_t i) const {
    auto mask = kinds.empty() ? CellMask{} : CellMask{fractions[i], kinds[i]};
    return GridFields::Components(moments[i], mask, level, geometry);
  }
};

using VolumeSamples =
    std::function<void(std::function<void(VolumeTile const&)> const&)>;

void WriteGridPlotfile(std::string const& path,
                       std::span<VolumeLevel const> levels,
                       VolumeSamples const& sample, std::size_t max_bytes);
#if LBM_ENABLE_CGNS
void WriteGridCgns(std::string const& path, std::span<VolumeLevel const> levels,
                   VolumeSamples const& sample, std::size_t max_bytes);
#endif
} // namespace lbm3d
#endif
