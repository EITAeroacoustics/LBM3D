#ifndef LBM3D_VOLUME_FORMAT_H_
#define LBM3D_VOLUME_FORMAT_H_

#include <ArrayCapacity.H>
#include <string>

namespace lbm3d {

enum class VolumeFormat { Xdmf, Plotfile, Cgns };

// One sink per volume. The limit applies to temporary host field expansion,
// not to the shared, bounded tile buffers or to the on-disk file size.
struct VolumeRequest {
  std::string prefix;
  VolumeFormat format = VolumeFormat::Xdmf;
  int max_staging_mib = 2048;

  std::size_t MaxBytes() const {
    return ArrayCapacity::Bytes(max_staging_mib, 1u << 20);
  }
  std::string Directory() const {
    return prefix + (format == VolumeFormat::Plotfile ? ".plt" : ".cgns");
  }
};
} // namespace lbm3d
#endif
