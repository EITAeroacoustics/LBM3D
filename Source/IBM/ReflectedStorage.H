#ifndef LBM3D_IBM_REFLECTED_STORAGE_H_
#define LBM3D_IBM_REFLECTED_STORAGE_H_

#include <cstddef>

namespace lbm3d::ibm::detail {

// Logical payload of owned vectors and boundary plans. sizeof never reads
// device memory, including when a local plan has no entries.
template <class... Arrays> std::size_t PayloadBytes(Arrays const&... arrays) {
  return ((arrays.size() * sizeof(*arrays.data())) + ...);
}

struct ReflectedStorage {
  std::size_t host = 0, device = 0, pinned = 0;
};

} // namespace lbm3d::ibm::detail

#endif
