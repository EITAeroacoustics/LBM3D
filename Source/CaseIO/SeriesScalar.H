#ifndef LBM3D_SERIES_SCALAR_H_
#define LBM3D_SERIES_SCALAR_H_

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace lbm3d::series {
enum class Scalar { Float64, Int32, UInt8, Int64, UInt64 };
constexpr std::size_t Width(Scalar type) {
  return type == Scalar::UInt8 ? 1 : type == Scalar::Int32 ? 4 : 8;
}
template <class T> constexpr Scalar Kind() {
  if constexpr (std::is_same_v<T, double>)
    return Scalar::Float64;
  else if constexpr (std::is_same_v<T, std::int32_t>)
    return Scalar::Int32;
  else if constexpr (std::is_same_v<T, std::uint64_t>)
    return Scalar::UInt64;
  else {
    static_assert(std::is_same_v<T, std::int64_t>);
    return Scalar::Int64;
  }
}
} // namespace lbm3d::series
#endif
