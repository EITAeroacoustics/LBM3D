#ifndef LBM3D_FIELD_BUFFER_H_
#define LBM3D_FIELD_BUFFER_H_

#include <AMReX_Arena.H>
#include <AMReX_GpuAllocators.H>
#include <AMReX_PODVector.H>
#include <cstddef>

namespace lbm3d {
// Synchronous output scratch. Use pageable CPU memory even on CUDA
// builds. Each writer overwrites its selected elements before a consumer
// borrows them.
template <class T> class FieldBuffer {
  using Allocator = amrex::PolymorphicArenaAllocator<T>;
  amrex::PODVector<T, Allocator> m_values{Allocator{amrex::The_Cpu_Arena()}};

public:
  T* ForWrite(std::size_t count) {
    AMREX_ALWAYS_ASSERT(count > 0);
    if (m_values.size() < count) {
      m_values.clear();
      m_values.resize(count, amrex::GrowthStrategy::Exact);
    }
    return m_values.data();
  }

  std::size_t CapacityBytes() const { return m_values.capacity() * sizeof(T); }
  T const* data() const { return m_values.data(); }
};
} // namespace lbm3d
#endif
