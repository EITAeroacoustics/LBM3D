#ifndef LBM3D_IBM_SURFEL_SWEPT_EXCHANGE_H_
#define LBM3D_IBM_SURFEL_SWEPT_EXCHANGE_H_

#include "SurfelGather.H"

#include <array>
#include <map>
#include <vector>

namespace lbm3d::ibm {

struct SourceDirection {
  std::array<int, 3> cell;
  int direction;

  bool operator<(SourceDirection const& other) const {
    return cell < other.cell ||
           (cell == other.cell && direction < other.direction);
  }
};

using SweptVolumes = std::map<SourceDirection, double>;

// Collective initialization exchange. Every source rank receives the exact
// support records that subtract volume from its own direct transport. The
// reduction order follows rank-independent surface identifiers.
SweptVolumes
ExchangeSurfelSweptVolumes(std::vector<SurfelBoxData> const& local_boxes,
                           SurfelGatherPlan const& gather_plan);

} // namespace lbm3d::ibm

#endif
