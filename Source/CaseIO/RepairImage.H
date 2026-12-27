#ifndef LBM3D_REPAIR_IMAGE_H_
#define LBM3D_REPAIR_IMAGE_H_

namespace lbm3d::case_io {
// Single process only. The source is a validated private serial image.
// The MPIO destination must not exist. Publication remains the caller's job.
[[nodiscard]] bool CopyRepairImage(char const* input, char const* output);
} // namespace lbm3d::case_io
#endif
