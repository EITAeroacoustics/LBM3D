#ifndef LBM3D_DEVICE_TELEMETRY_H_
#define LBM3D_DEVICE_TELEMETRY_H_

#include <AMReX_Gpu.H>
#include <iomanip>
#include <sstream>
#include <string>

namespace lbm3d::input {
#ifdef AMREX_USE_CUDA
// A borrowed pointer can carry the default arena even for external host
// storage. A mapped alias is insufficient: kernels use this exact address.
inline bool BorrowedDeviceAddress(void const* ptr) {
  cudaPointerAttributes attributes{};
  return cudaPointerGetAttributes(&attributes, ptr) == cudaSuccess &&
         attributes.type != cudaMemoryTypeUnregistered &&
         attributes.devicePointer == ptr;
}

// AMReX exposes the selected device but not its physical UUID. After
// scheduler binding every process can see the same local ordinal.
inline std::string DeviceUUID() {
  cudaDeviceProp properties{};
  AMREX_GPU_SAFE_CALL(
      cudaGetDeviceProperties(&properties, amrex::Gpu::Device::deviceId()));
  std::ostringstream uuid;
  uuid << std::hex << std::setfill('0');
  for (unsigned char byte : properties.uuid.bytes)
    uuid << std::setw(2) << static_cast<unsigned>(byte);
  return uuid.str();
}
#elif defined(AMREX_USE_GPU)
inline std::string DeviceUUID() { return {}; }
#endif

#ifdef AMREX_USE_GPU
// This sample covers all processes on the device, not just AMReX arenas.
inline std::size_t DeviceUsedBytes() {
  using Device = amrex::Gpu::Device;
  auto const free = Device::freeMemAvailable();
  auto const total = Device::totalGlobalMem();
  AMREX_ALWAYS_ASSERT(free <= total);
  return total - free;
}
#endif
} // namespace lbm3d::input
#endif
